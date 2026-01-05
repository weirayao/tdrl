"""
Generate MoE-CRL Dataset

Script to generate and save MoE-CRL synthetic datasets for training.

Usage:
    python gen_moe_dataset.py --output_dir /path/to/data --n_train 1000

Causal order: weights -> z -> x
"""

import os
import argparse
import numpy as np
from typing import List, Optional

from moe_data_generator import MoEDataGenerator, TriangleVisualizer


def generate_and_save_dataset(
    output_dir: str,
    dataset_name: str = "moe_data",
    n_train: int = 1000,
    n_val: int = 100,
    n_test: int = 100,
    T: int = 200,
    z_dim: int = 3,
    x_dim: int = 10,
    n_experts: int = 3,
    lag: int = 1,
    noise_std: float = 0.1,
    weights_modes: Optional[List[str]] = None,
    seed: int = 42,
    visualize: bool = True
):
    """
    Generate and save MoE-CRL dataset

    Args:
        output_dir: Root output directory
        dataset_name: Name of the dataset
        n_train: Number of training sequences
        n_val: Number of validation sequences
        n_test: Number of test sequences
        T: Length of each sequence
        z_dim: Latent dimension
        x_dim: Observation dimension
        n_experts: Number of experts (K=3 recommended)
        lag: Temporal lag
        noise_std: Noise standard deviation
        weights_modes: List of weight generation modes
        seed: Random seed
        visualize: Whether to save visualizations
    """
    if weights_modes is None:
        weights_modes = ['smooth_transition', 'oscillation', 'cyclic', 'random_smooth']

    # Create output directory
    dataset_dir = os.path.join(output_dir, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)

    print(f"Generating MoE-CRL dataset...")
    print(f"  Output: {dataset_dir}")
    print(f"  z_dim: {z_dim}, x_dim: {x_dim}, n_experts: {n_experts}")
    print(f"  lag: {lag}, T: {T}, noise_std: {noise_std}")
    print(f"  Modes: {weights_modes}")

    # Initialize generator
    generator = MoEDataGenerator(
        z_dim=z_dim,
        x_dim=x_dim,
        n_experts=n_experts,
        lag=lag,
        seed=seed
    )

    # Generate datasets
    splits = {
        'train': n_train,
        'val': n_val,
        'test': n_test
    }

    for split, n_sequences in splits.items():
        print(f"\nGenerating {split} set ({n_sequences} sequences)...")

        # Use different seed for each split
        split_seed = seed + hash(split) % 1000
        generator.rng = np.random.RandomState(split_seed)

        data = generator.generate_dataset(
            n_sequences=n_sequences,
            T=T,
            weights_modes=weights_modes,
            noise_std=noise_std
        )

        # Save data
        save_path = os.path.join(dataset_dir, f"{split}.npz")
        np.savez(
            save_path,
            x=data['x'],
            z=data['z'],
            weights=data['weights']
        )

        print(f"  Saved to: {save_path}")
        print(f"  x shape: {data['x'].shape}")
        print(f"  z shape: {data['z'].shape}")
        print(f"  weights shape: {data['weights'].shape}")

    # Save generator parameters
    params_path = os.path.join(dataset_dir, "generator_params.npz")
    generator.save_parameters(params_path)
    print(f"\nSaved generator parameters to: {params_path}")

    # Save config
    config = {
        'z_dim': z_dim,
        'x_dim': x_dim,
        'n_experts': n_experts,
        'lag': lag,
        'T': T,
        'noise_std': noise_std,
        'weights_modes': weights_modes,
        'seed': seed,
        'n_train': n_train,
        'n_val': n_val,
        'n_test': n_test
    }

    config_path = os.path.join(dataset_dir, "config.npz")
    np.savez(config_path, **config)
    print(f"Saved config to: {config_path}")

    # Generate visualizations
    if visualize and n_experts == 3:
        print("\nGenerating visualizations...")
        viz_dir = os.path.join(dataset_dir, "visualizations")
        os.makedirs(viz_dir, exist_ok=True)

        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt

        viz = TriangleVisualizer()

        # Load test data for visualization
        test_data = np.load(os.path.join(dataset_dir, "test.npz"))

        # Visualize a few example trajectories
        n_examples = min(4, n_test)
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        axes = axes.flatten()

        for i in range(n_examples):
            ax = axes[i]
            viz.plot_space(ax)
            weights = test_data['weights'][i]
            viz.plot_trajectory(weights, ax, label=f'Seq {i}')
            ax.set_title(f'Test Sequence {i}')
            ax.legend()

        plt.tight_layout()
        plt.savefig(os.path.join(viz_dir, "example_trajectories.png"),
                   dpi=150, bbox_inches='tight')
        plt.close()

        # Visualize weight time series for one sequence
        weights = test_data['weights'][0]
        fig = viz.plot_weight_timeseries(weights, title='Weight Time Series (Test Seq 0)')
        plt.savefig(os.path.join(viz_dir, "weight_timeseries.png"),
                   dpi=150, bbox_inches='tight')
        plt.close()

        # Visualize each mode
        for mode in weights_modes:
            _, _, weights = generator.generate_sequence(T, weights_mode=mode)

            fig, ax = plt.subplots(figsize=(8, 8))
            viz.plot_space(ax)
            viz.plot_trajectory(weights, ax, label=mode)
            ax.set_title(f'Mode: {mode}')
            ax.legend()
            plt.savefig(os.path.join(viz_dir, f"mode_{mode}.png"),
                       dpi=150, bbox_inches='tight')
            plt.close()

        print(f"  Saved visualizations to: {viz_dir}")

    print("\nDataset generation complete!")
    return dataset_dir


def main():
    parser = argparse.ArgumentParser(description='Generate MoE-CRL dataset')

    parser.add_argument('--output_dir', type=str, default='/srv/data/lily/data',
                       help='Root output directory')
    parser.add_argument('--dataset_name', type=str, default='moe_data',
                       help='Dataset name')
    parser.add_argument('--n_train', type=int, default=1000,
                       help='Number of training sequences')
    parser.add_argument('--n_val', type=int, default=100,
                       help='Number of validation sequences')
    parser.add_argument('--n_test', type=int, default=100,
                       help='Number of test sequences')
    parser.add_argument('--T', type=int, default=200,
                       help='Sequence length')
    parser.add_argument('--z_dim', type=int, default=3,
                       help='Latent dimension')
    parser.add_argument('--x_dim', type=int, default=10,
                       help='Observation dimension')
    parser.add_argument('--n_experts', type=int, default=3,
                       help='Number of experts (K=3 for visualization)')
    parser.add_argument('--lag', type=int, default=1,
                       help='Temporal lag')
    parser.add_argument('--noise_std', type=float, default=0.1,
                       help='Transition noise std')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--no_visualize', action='store_true',
                       help='Disable visualization')

    args = parser.parse_args()

    generate_and_save_dataset(
        output_dir=args.output_dir,
        dataset_name=args.dataset_name,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        T=args.T,
        z_dim=args.z_dim,
        x_dim=args.x_dim,
        n_experts=args.n_experts,
        lag=args.lag,
        noise_std=args.noise_std,
        seed=args.seed,
        visualize=not args.no_visualize
    )


if __name__ == '__main__':
    main()
