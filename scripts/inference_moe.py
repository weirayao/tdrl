"""
MoE-CRL Inference and Evaluation Script

Uses trained experts + linear solver gate for inference.
Gate solves: weights = argmin_w ||x - Σ w_k * x_k||² s.t. w on simplex

Usage:
    # Inference with checkpoint list
    python scripts/inference_moe.py --ckpt_list /path/to/expert_checkpoints.yaml

    # Inference with individual checkpoints
    python scripts/inference_moe.py --ckpts expert0.ckpt expert1.ckpt expert2.ckpt

    # With visualization
    python scripts/inference_moe.py --ckpt_list /path/to/expert_checkpoints.yaml --visualize
"""

import os
import yaml
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from LiLY.modules.moe_process import SingleExpert, MoEInference
from LiLY.datasets.moe_dataset import MoEDataset
from LiLY.tools.moe_data_generator import TriangleVisualizer
from LiLY.modules.metrics.correlation import compute_mcc


def load_experts(ckpt_list_path=None, ckpt_paths=None, device='cpu'):
    """Load trained experts from checkpoints"""

    if ckpt_list_path is not None:
        with open(ckpt_list_path, 'r') as f:
            ckpt_dict = yaml.safe_load(f)
        # Sort by expert_id
        ckpt_paths = [ckpt_dict[k] for k in sorted(ckpt_dict.keys())]

    experts = []
    for i, ckpt_path in enumerate(ckpt_paths):
        print(f"Loading expert {i} from {ckpt_path}")
        expert = SingleExpert.load_from_checkpoint(ckpt_path, map_location=device)
        expert.to(device)
        expert.eval()
        experts.append(expert)

    return experts


def evaluate(moe_inference, dataloader, device='cpu'):
    """
    Evaluate model on dataset

    Returns:
        dict with metrics
    """
    all_z_true = []
    all_z_pred = []
    all_weights_true = []
    all_weights_pred = []
    all_recon_mse = []

    for batch in dataloader:
        x = batch['x'].to(device)
        z_true = batch['z']
        weights_true = batch['weights']

        # Inference with linear solver
        x_recon, weights_pred, expert_recons = moe_inference.infer(x)

        # Compute reconstruction MSE
        recon_mse = torch.mean((x - x_recon) ** 2, dim=(1, 2)).cpu().numpy()
        all_recon_mse.append(recon_mse)

        # Get combined latents
        latents, _ = moe_inference.get_latents(x)
        weights_torch = torch.tensor(weights_pred, dtype=torch.float32, device=device)
        z_pred = torch.zeros_like(latents[0])
        for k, lat in enumerate(latents):
            z_pred += weights_torch[:, k:k+1, None] * lat

        # Collect results
        all_z_true.append(z_true.numpy())
        all_z_pred.append(z_pred.cpu().numpy())

        # Average weights over time for comparison
        avg_weights_true = weights_true.mean(dim=1).numpy()  # [BS, K]
        all_weights_true.append(avg_weights_true)
        all_weights_pred.append(weights_pred)

    # Concatenate
    z_true = np.concatenate(all_z_true, axis=0)
    z_pred = np.concatenate(all_z_pred, axis=0)
    weights_true = np.concatenate(all_weights_true, axis=0)
    weights_pred = np.concatenate(all_weights_pred, axis=0)
    recon_mse = np.concatenate(all_recon_mse, axis=0)

    # Compute weight metrics
    weight_mse = np.mean((weights_true - weights_pred) ** 2)
    weight_mae = np.mean(np.abs(weights_true - weights_pred))

    # Cosine similarity
    dot = np.sum(weights_true * weights_pred, axis=1)
    norm_true = np.linalg.norm(weights_true, axis=1)
    norm_pred = np.linalg.norm(weights_pred, axis=1)
    cosine_sim = np.mean(dot / (norm_true * norm_pred + 1e-8))

    # Compute MCC for latent recovery
    z_true_flat = z_true.reshape(-1, z_true.shape[-1]).T
    z_pred_flat = z_pred.reshape(-1, z_pred.shape[-1]).T
    mcc = compute_mcc(z_pred_flat, z_true_flat, method='Pearson')

    results = {
        'mcc': mcc,
        'recon_mse': np.mean(recon_mse),
        'weight_mse': weight_mse,
        'weight_mae': weight_mae,
        'cosine_similarity': cosine_sim,
        'z_true': z_true,
        'z_pred': z_pred,
        'weights_true': weights_true,
        'weights_pred': weights_pred
    }

    return results


def visualize_results(results, output_dir, n_experts=3):
    """Visualize weight prediction results"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)

    weights_true = results['weights_true']
    weights_pred = results['weights_pred']

    if n_experts == 3:
        # Simplex visualization
        viz = TriangleVisualizer()

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # True weights
        ax = axes[0]
        viz._draw_triangle(ax)
        points = np.array([viz.weights_to_point(w) for w in weights_true])
        ax.scatter(points[:, 0], points[:, 1], c='blue', alpha=0.5, s=20)
        ax.set_title('Ground Truth Weights')

        # Predicted weights
        ax = axes[1]
        viz._draw_triangle(ax)
        points = np.array([viz.weights_to_point(w) for w in weights_pred])
        ax.scatter(points[:, 0], points[:, 1], c='red', alpha=0.5, s=20)
        ax.set_title('Predicted Weights (Linear Solver)')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'weights_simplex.png'),
                    dpi=150, bbox_inches='tight')
        plt.close()

    # Per-expert scatter plot
    fig, axes = plt.subplots(1, n_experts, figsize=(5*n_experts, 5))
    if n_experts == 1:
        axes = [axes]

    for k in range(n_experts):
        ax = axes[k]
        ax.scatter(weights_true[:, k], weights_pred[:, k], alpha=0.5, s=20)
        ax.plot([0, 1], [0, 1], 'k--', lw=1)
        ax.set_xlabel(f'True w_{k}')
        ax.set_ylabel(f'Predicted w_{k}')
        ax.set_title(f'Expert {k}')
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)

        # Compute correlation
        corr = np.corrcoef(weights_true[:, k], weights_pred[:, k])[0, 1]
        ax.text(0.05, 0.95, f'r = {corr:.3f}', transform=ax.transAxes,
                fontsize=12, verticalalignment='top')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'weights_scatter.png'),
                dpi=150, bbox_inches='tight')
    plt.close()

    # Metrics summary
    fig, ax = plt.subplots(figsize=(8, 5))
    metrics = ['mcc', 'recon_mse', 'weight_mse', 'cosine_similarity']
    values = [results.get(m, 0) for m in metrics]
    colors = ['#2ecc71', '#e74c3c', '#3498db', '#9b59b6']
    bars = ax.bar(metrics, values, color=colors)
    ax.set_ylabel('Value')
    ax.set_title('Evaluation Metrics')

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'metrics_summary.png'),
                dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Visualizations saved to: {output_dir}")


def main(args):
    device = 'cuda' if torch.cuda.is_available() and args.gpu else 'cpu'
    print(f"Using device: {device}")

    # Load experts
    experts = load_experts(
        ckpt_list_path=args.ckpt_list,
        ckpt_paths=args.ckpts,
        device=device
    )
    n_experts = len(experts)
    print(f"Loaded {n_experts} experts")

    # Create MoE inference wrapper with linear solver
    moe_inference = MoEInference(experts, device=device)

    # Load test data
    test_data = MoEDataset(
        directory=args.data_dir,
        dataset_name=args.dataset,
        split='test'
    )
    print(f"Test samples: {len(test_data)}")

    test_loader = DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4
    )

    # Evaluate
    print("\nEvaluating with linear solver gate...")
    results = evaluate(moe_inference, test_loader, device)

    # Print metrics
    print("\n" + "=" * 60)
    print("Evaluation Results (Linear Solver Gate)")
    print("=" * 60)
    print(f"MCC (latent recovery):     {results['mcc']:.4f}")
    print(f"Reconstruction MSE:        {results['recon_mse']:.6f}")
    print(f"Weight MSE:                {results['weight_mse']:.6f}")
    print(f"Weight MAE:                {results['weight_mae']:.6f}")
    print(f"Weight Cosine Similarity:  {results['cosine_similarity']:.4f}")
    print("=" * 60)

    # Visualize if requested
    if args.visualize:
        output_dir = args.output_dir or './moe_results'
        visualize_results(results, output_dir, n_experts)

    # Save results if requested
    if args.save_results:
        output_dir = args.output_dir or '.'
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, 'evaluation_results.npz')
        np.savez(
            output_path,
            z_true=results['z_true'],
            z_pred=results['z_pred'],
            weights_true=results['weights_true'],
            weights_pred=results['weights_pred'],
            mcc=results['mcc'],
            recon_mse=results['recon_mse'],
            weight_mse=results['weight_mse'],
            weight_mae=results['weight_mae'],
            cosine_similarity=results['cosine_similarity']
        )
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MoE-CRL Inference")

    parser.add_argument(
        '--ckpt_list',
        type=str,
        default=None,
        help='Path to expert_checkpoints.yaml'
    )

    parser.add_argument(
        '--ckpts',
        type=str,
        nargs='+',
        default=None,
        help='Paths to individual expert checkpoints'
    )

    parser.add_argument(
        '--data_dir',
        type=str,
        default='/srv/data/lily',
        help='Data directory'
    )

    parser.add_argument(
        '--dataset',
        type=str,
        default='moe_data',
        help='Dataset name'
    )

    parser.add_argument(
        '--batch_size',
        type=int,
        default=32,
        help='Batch size'
    )

    parser.add_argument(
        '--gpu',
        action='store_true',
        help='Use GPU if available'
    )

    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Generate visualizations'
    )

    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Output directory for visualizations'
    )

    parser.add_argument(
        '--save_results',
        action='store_true',
        help='Save evaluation results to npz'
    )

    args = parser.parse_args()

    if args.ckpt_list is None and args.ckpts is None:
        parser.error("Either --ckpt_list or --ckpts must be provided")

    main(args)
