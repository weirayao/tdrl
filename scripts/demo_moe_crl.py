#!/usr/bin/env python
"""
MoE-CRL Demo Script

Demonstrates the MoE-CRL data generation and visualization workflow.

Causal order:
    Data Generation: weights_t -> z_t -> x_t (weights are the first cause)
    Model Inference: x_t -> z_t -> weights_pred (to be implemented)
    Visualization:   weights -> barycentric coords -> point in triangle (K=3)
"""

import os
import sys
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from LiLY.tools.moe_data_generator import (
    MoEDataGenerator,
    TriangleVisualizer,
    compute_weight_metrics
)


def main():
    print("=" * 60)
    print("MoE-CRL Demo: Mixture of Experts Causal Representation Learning")
    print("=" * 60)

    # Configuration
    z_dim = 3
    x_dim = 10
    n_experts = 3  # K=3 for triangle visualization
    lag = 1
    T = 200
    seed = 42

    print(f"\nConfiguration:")
    print(f"  z_dim: {z_dim}")
    print(f"  x_dim: {x_dim}")
    print(f"  n_experts: {n_experts}")
    print(f"  lag: {lag}")
    print(f"  T: {T}")

    # 1. Initialize data generator
    print("\n" + "-" * 60)
    print("1. Initializing MoE Data Generator")
    print("-" * 60)

    generator = MoEDataGenerator(
        z_dim=z_dim,
        x_dim=x_dim,
        n_experts=n_experts,
        lag=lag,
        seed=seed
    )

    print(f"  Created generator with {n_experts} experts")
    print(f"  Transition matrix shapes: {[m.shape for m in generator.transition_matrices]}")
    print(f"  Mixing matrix shapes: {[m.shape for m in generator.mixing_matrices]}")

    # 2. Generate data with different modes
    print("\n" + "-" * 60)
    print("2. Generating Data (Causal Order: weights -> z -> x)")
    print("-" * 60)

    modes = ['smooth_transition', 'oscillation', 'cyclic', 'random_smooth']

    for mode in modes:
        x, z, weights = generator.generate_sequence(T, weights_mode=mode)
        print(f"\n  Mode: {mode}")
        print(f"    x shape: {x.shape} (observations)")
        print(f"    z shape: {z.shape} (latent states)")
        print(f"    weights shape: {weights.shape} (mechanism weights)")
        print(f"    weights sum check: {weights.sum(axis=1).mean():.6f} (should be 1.0)")

    # 3. Verify causal structure
    print("\n" + "-" * 60)
    print("3. Verifying Causal Structure")
    print("-" * 60)

    x, z, weights = generator.generate_sequence(T, weights_mode='cyclic')

    # Check that different experts produce different transitions
    z_history = z[:lag].reshape(1, lag, z_dim)  # Use first time step as history
    expert_outputs = []
    for k in range(n_experts):
        output = generator.transition_expert_k(z_history.squeeze(), k)
        expert_outputs.append(output)
        print(f"  Expert {k} output: {output[:3]}... (first 3 dims)")

    # Check that experts are different
    for i in range(n_experts):
        for j in range(i + 1, n_experts):
            diff = np.linalg.norm(expert_outputs[i] - expert_outputs[j])
            print(f"  ||E{i} - E{j}||: {diff:.4f}")

    # 4. Visualization (if matplotlib available)
    print("\n" + "-" * 60)
    print("4. Triangle Visualization (K=3 Barycentric Coordinates)")
    print("-" * 60)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        viz = TriangleVisualizer()

        # Create output directory
        output_dir = os.path.join(os.path.dirname(__file__), '..', 'demo_output')
        os.makedirs(output_dir, exist_ok=True)

        # Plot each mode
        for mode in modes:
            _, _, weights = generator.generate_sequence(T, weights_mode=mode)

            fig, ax = plt.subplots(figsize=(8, 8))
            viz.plot_space(ax)
            viz.plot_trajectory(weights, ax, label=mode)
            ax.set_title(f'Mechanism Trajectory: {mode}')
            ax.legend()

            save_path = os.path.join(output_dir, f'trajectory_{mode}.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  Saved: {save_path}")

        # 5. Simulate prediction and compare
        print("\n" + "-" * 60)
        print("5. Simulating Weight Prediction (with noise)")
        print("-" * 60)

        _, _, weights_true = generator.generate_sequence(T, weights_mode='cyclic')

        # Simulate noisy prediction (in real case, this comes from model)
        noise_levels = [0.05, 0.1, 0.2]

        for noise in noise_levels:
            weights_pred = weights_true + np.random.randn(*weights_true.shape) * noise
            # Ensure on simplex
            weights_pred = np.exp(weights_pred)
            weights_pred = weights_pred / weights_pred.sum(axis=1, keepdims=True)

            # Compute metrics
            metrics = compute_weight_metrics(weights_true, weights_pred)

            print(f"\n  Noise level: {noise}")
            print(f"    MSE: {metrics['mse']:.6f}")
            print(f"    MAE: {metrics['mae']:.6f}")
            print(f"    Cosine Similarity: {metrics['cosine_similarity']:.6f}")
            print(f"    JS Divergence: {metrics['js_divergence']:.6f}")

            # Save comparison plot
            fig = viz.compare_trajectories(
                weights_true, weights_pred,
                title=f'GT vs Predicted (noise={noise})'
            )
            save_path = os.path.join(output_dir, f'comparison_noise_{noise}.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"    Saved: {save_path}")

        print(f"\n  All visualizations saved to: {output_dir}")

    except ImportError:
        print("  matplotlib not available, skipping visualization")

    # 6. Generate dataset
    print("\n" + "-" * 60)
    print("6. Generating Full Dataset")
    print("-" * 60)

    dataset = generator.generate_dataset(
        n_sequences=10,
        T=100,
        weights_modes=modes
    )

    print(f"  Dataset shapes:")
    print(f"    x: {dataset['x'].shape}")
    print(f"    z: {dataset['z'].shape}")
    print(f"    weights: {dataset['weights'].shape}")

    # Verify data statistics
    print(f"\n  Data statistics:")
    print(f"    x mean: {dataset['x'].mean():.4f}, std: {dataset['x'].std():.4f}")
    print(f"    z mean: {dataset['z'].mean():.4f}, std: {dataset['z'].std():.4f}")
    print(f"    weights sum (per timestep): {dataset['weights'].sum(axis=-1).mean():.6f}")

    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)

    return generator, dataset


if __name__ == '__main__':
    main()
