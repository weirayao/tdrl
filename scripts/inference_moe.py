"""
MoE-CRL Inference and Evaluation Script

Usage:
    # Evaluate on test set
    python scripts/inference_moe.py \
        --checkpoint /path/to/checkpoint.ckpt \
        --data_dir /srv/data/lily/data \
        --dataset moe_data

    # Visualize weight predictions
    python scripts/inference_moe.py \
        --checkpoint /path/to/checkpoint.ckpt \
        --data_dir /srv/data/lily/data \
        --visualize --output_dir ./results
"""

import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from LiLY.modules.moe_process import MoEProcess
from LiLY.datasets.moe_dataset import MoEDataset
from LiLY.tools.moe_data_generator import (
    TriangleVisualizer,
    compute_weight_metrics
)


def load_model(checkpoint_path: str, device: str = 'cuda') -> MoEProcess:
    """Load trained model from checkpoint"""
    model = MoEProcess.load_from_checkpoint(checkpoint_path)
    model = model.to(device)
    model.eval()
    return model


def evaluate(model, dataloader, device='cuda'):
    """
    Evaluate model on dataset

    Returns:
        dict with metrics
    """
    model.eval()

    all_z_true = []
    all_z_pred = []
    all_weights_true = []
    all_weights_pred = []

    with torch.no_grad():
        for batch in dataloader:
            x = batch['x'].to(device)
            z_true = batch['z']
            weights_true = batch['weights']

            # Forward pass
            zs, mus, logvars, weights_pred = model(batch={'x': x})

            # Collect results
            all_z_true.append(z_true.cpu().numpy())
            all_z_pred.append(mus.cpu().numpy())
            all_weights_true.append(weights_true[:, model.lag:, :].cpu().numpy())
            all_weights_pred.append(weights_pred.cpu().numpy())

    # Concatenate
    z_true = np.concatenate(all_z_true, axis=0)
    z_pred = np.concatenate(all_z_pred, axis=0)
    weights_true = np.concatenate(all_weights_true, axis=0)
    weights_pred = np.concatenate(all_weights_pred, axis=0)

    # Compute weight metrics
    weight_metrics = compute_weight_metrics(weights_true, weights_pred)

    # Compute MCC for latent recovery
    from LiLY.modules.metrics.correlation import compute_mcc
    z_true_flat = z_true.reshape(-1, z_true.shape[-1]).T
    z_pred_flat = z_pred.reshape(-1, z_pred.shape[-1]).T
    mcc = compute_mcc(z_pred_flat, z_true_flat, method='Pearson')

    results = {
        'mcc': mcc,
        **weight_metrics,
        'z_true': z_true,
        'z_pred': z_pred,
        'weights_true': weights_true,
        'weights_pred': weights_pred
    }

    return results


def visualize_results(results, output_dir, n_samples=4):
    """
    Visualize weight prediction results

    Args:
        results: dict from evaluate()
        output_dir: output directory
        n_samples: number of samples to visualize
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)

    viz = TriangleVisualizer()
    weights_true = results['weights_true']
    weights_pred = results['weights_pred']

    # Visualize individual trajectories
    n_samples = min(n_samples, len(weights_true))

    for i in range(n_samples):
        fig = viz.compare_trajectories(
            weights_true[i],
            weights_pred[i],
            title=f'Sample {i}: GT vs Predicted Weights'
        )
        plt.savefig(
            os.path.join(output_dir, f'trajectory_comparison_{i}.png'),
            dpi=150, bbox_inches='tight'
        )
        plt.close()

        # Time series plot
        fig = viz.plot_weight_timeseries(
            weights_true[i],
            weights_pred[i],
            title=f'Sample {i}: Weight Time Series'
        )
        plt.savefig(
            os.path.join(output_dir, f'timeseries_{i}.png'),
            dpi=150, bbox_inches='tight'
        )
        plt.close()

    # Summary plot: aggregate metrics
    fig, ax = plt.subplots(figsize=(10, 6))
    metrics = ['mse', 'mae', 'cosine_similarity', 'js_divergence']
    values = [results.get(m, 0) for m in metrics]
    bars = ax.bar(metrics, values, color=['#e74c3c', '#3498db', '#2ecc71', '#9b59b6'])
    ax.set_ylabel('Value')
    ax.set_title(f'Weight Prediction Metrics (MCC: {results["mcc"]:.4f})')

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'metrics_summary.png'),
                dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Visualizations saved to: {output_dir}")


def main(args):
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    print(f"Using device: {device}")

    # Load model
    print(f"Loading model from: {args.checkpoint}")
    model = load_model(args.checkpoint, device)
    print(f"Model loaded: {model.n_experts} experts, z_dim={model.z_dim}, lag={model.lag}")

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
    print("\nEvaluating...")
    results = evaluate(model, test_loader, device)

    # Print metrics
    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    print(f"MCC (latent recovery):     {results['mcc']:.4f}")
    print(f"Weight MSE:                {results['mse']:.6f}")
    print(f"Weight MAE:                {results['mae']:.6f}")
    print(f"Weight Cosine Similarity:  {results['cosine_similarity']:.4f}")
    print(f"Weight JS Divergence:      {results['js_divergence']:.6f}")
    print("=" * 50)

    # Visualize if requested
    if args.visualize:
        output_dir = args.output_dir or './moe_results'
        visualize_results(results, output_dir, n_samples=args.n_vis)

    # Save results if requested
    if args.save_results:
        output_path = os.path.join(
            args.output_dir or '.',
            'evaluation_results.npz'
        )
        np.savez(
            output_path,
            z_true=results['z_true'],
            z_pred=results['z_pred'],
            weights_true=results['weights_true'],
            weights_pred=results['weights_pred'],
            mcc=results['mcc'],
            mse=results['mse'],
            mae=results['mae'],
            cosine_similarity=results['cosine_similarity'],
            js_divergence=results['js_divergence']
        )
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MoE-CRL Inference")

    parser.add_argument(
        '--checkpoint', '-c',
        type=str,
        required=True,
        help='Path to model checkpoint'
    )

    parser.add_argument(
        '--data_dir',
        type=str,
        default='/srv/data/lily/data',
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
        '--n_vis',
        type=int,
        default=4,
        help='Number of samples to visualize'
    )

    parser.add_argument(
        '--save_results',
        action='store_true',
        help='Save evaluation results to npz'
    )

    parser.add_argument(
        '--cpu',
        action='store_true',
        help='Force CPU inference'
    )

    args = parser.parse_args()
    main(args)
