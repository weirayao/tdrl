"""
MoE-CRL Synthetic Data Generator

Causal order: weights -> z -> x (weights are the first cause)

Data Generation Process:
    Step 1: Generate mechanism weights sequence (first cause)
            weights_t in Simplex^{K-1}, t = 1, ..., T
    Step 2: Use weights to combine multiple expert transitions
            z_t = sum_k w_{t,k} * f_k(z_{t-L:t-1}, eps_t)
    Step 3: Apply mixing function to get observations
            x_t = g(z_t)
"""

import numpy as np
from typing import Tuple, List, Optional
from scipy.stats import ortho_group


class MoEDataGenerator:
    """
    MoE-CRL Synthetic Data Generator

    Causal order: weights -> z -> x
    """

    def __init__(
        self,
        z_dim: int = 3,
        x_dim: int = 10,
        n_experts: int = 3,  # K=3 for perfect visualization
        lag: int = 1,
        n_mixing_layers: int = 3,
        neg_slope: float = 0.2,
        seed: int = 42
    ):
        """
        Args:
            z_dim: Dimension of latent space
            x_dim: Dimension of observation space
            n_experts: Number of expert transitions (K=3 recommended for visualization)
            lag: Number of time lags for transition
            n_mixing_layers: Number of layers in mixing function
            neg_slope: Negative slope for leaky ReLU
            seed: Random seed
        """
        self.z_dim = z_dim
        self.x_dim = x_dim
        self.n_experts = n_experts
        self.lag = lag
        self.n_mixing_layers = n_mixing_layers
        self.neg_slope = neg_slope
        self.rng = np.random.RandomState(seed)

        # Initialize transition matrices for each expert
        self.transition_matrices = [
            self._init_transition_matrix() for _ in range(n_experts)
        ]

        # Initialize mixing function parameters
        self.mixing_matrices = self._init_mixing_matrices()

    def _init_transition_matrix(self) -> np.ndarray:
        """Initialize transition matrix for one expert with stability guarantee"""
        A = self.rng.randn(self.z_dim, self.z_dim * self.lag) * 0.5
        # Ensure stability (spectral radius < 1)
        u, s, vh = np.linalg.svd(A, full_matrices=False)
        s = np.clip(s, 0, 0.9)
        return u @ np.diag(s) @ vh

    def _init_mixing_matrices(self) -> List[np.ndarray]:
        """Initialize mixing function matrices (orthogonal for invertibility)"""
        matrices = []
        for l in range(self.n_mixing_layers - 1):
            if l == 0:
                # First layer: z_dim -> x_dim
                A = self.rng.randn(self.x_dim, self.z_dim)
                # Make well-conditioned
                u, s, vh = np.linalg.svd(A, full_matrices=False)
                s = np.clip(s, 0.5, 2.0)
                A = u @ np.diag(s) @ vh
            else:
                # Subsequent layers: x_dim -> x_dim (orthogonal)
                A = ortho_group.rvs(self.x_dim, random_state=self.rng)
            matrices.append(A)
        return matrices

    def _leaky_relu(self, x: np.ndarray) -> np.ndarray:
        """Leaky ReLU activation"""
        return np.where(x > 0, x, self.neg_slope * x)

    def transition_expert_k(self, z_history: np.ndarray, k: int) -> np.ndarray:
        """
        Compute transition for expert k

        Args:
            z_history: [lag, z_dim] history of latent states
            k: Expert index

        Returns:
            [z_dim] mean of z_t
        """
        z_flat = z_history.flatten()  # [lag * z_dim]
        return self.transition_matrices[k] @ z_flat

    def mixing_function(self, z: np.ndarray) -> np.ndarray:
        """
        Mixing function: z -> x
        Uses MLP with leaky ReLU

        Args:
            z: [z_dim] latent state

        Returns:
            [x_dim] observation
        """
        h = z
        for A in self.mixing_matrices:
            h = self._leaky_relu(h)
            h = A @ h
        return h

    def generate_weights_sequence(
        self,
        T: int,
        mode: str = 'smooth_transition'
    ) -> np.ndarray:
        """
        Generate weights sequence (the first cause!)

        Args:
            T: Sequence length
            mode: Generation mode
                - 'smooth_transition': Smoothly transition from one expert to another
                - 'oscillation': Oscillate between two experts
                - 'cyclic': Cycle through all experts
                - 'random_smooth': Random but smooth changes
                - 'stationary': Fixed weights (baseline)

        Returns:
            weights: [T, K] mechanism weights at each time step
        """
        K = self.n_experts
        weights = np.zeros((T, K))

        if mode == 'smooth_transition':
            # Smoothly transition E0 -> E1 -> E2
            for t in range(T):
                phase = t / T * 2  # 0 -> 2
                if phase < 1:
                    # E0 -> E1
                    alpha = 0.5 - 0.5 * np.cos(np.pi * phase)
                    weights[t, 0] = 1 - alpha
                    weights[t, 1] = alpha
                else:
                    # E1 -> E2
                    alpha = 0.5 - 0.5 * np.cos(np.pi * (phase - 1))
                    weights[t, 1] = 1 - alpha
                    weights[t, 2] = alpha

        elif mode == 'oscillation':
            # Oscillate between E0 and E1
            t_arr = np.linspace(0, 4 * np.pi, T)
            alpha = 0.5 + 0.5 * np.sin(t_arr)
            weights[:, 0] = alpha
            weights[:, 1] = 1 - alpha

        elif mode == 'cyclic':
            # Cycle: E0 -> E1 -> E2 -> E0
            for t in range(T):
                phase = t / T * K
                k = int(phase) % K
                k_next = (k + 1) % K
                alpha = phase - int(phase)
                alpha_smooth = 0.5 - 0.5 * np.cos(np.pi * alpha)
                weights[t, k] = 1 - alpha_smooth
                weights[t, k_next] = alpha_smooth

        elif mode == 'random_smooth':
            # Random but smooth (using low-frequency Fourier components)
            n_freq = 3
            for k in range(K):
                signal = np.zeros(T)
                for f in range(1, n_freq + 1):
                    phase = self.rng.rand() * 2 * np.pi
                    signal += np.sin(2 * np.pi * f * np.arange(T) / T + phase) / f
                weights[:, k] = signal
            # Softmax normalization
            weights = np.exp(weights)
            weights = weights / weights.sum(axis=1, keepdims=True)

        elif mode == 'stationary':
            # Fixed weights (equal mixture)
            weights[:, :] = 1.0 / K

        elif mode == 'single_expert':
            # Single expert dominates (for testing)
            expert_idx = self.rng.randint(0, K)
            weights[:, expert_idx] = 1.0

        else:
            raise ValueError(f"Unknown mode: {mode}")

        return weights

    def generate_sequence(
        self,
        T: int,
        weights: Optional[np.ndarray] = None,
        weights_mode: str = 'smooth_transition',
        noise_std: float = 0.1
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate complete data sequence

        Causal order: weights -> z -> x

        Args:
            T: Sequence length
            weights: Pre-specified weights [T, K], or None to generate
            weights_mode: Mode for weight generation (if weights is None)
            noise_std: Standard deviation of transition noise

        Returns:
            x: [T, x_dim] observations
            z: [T, z_dim] latent states (ground truth)
            weights: [T, K] mechanism weights (ground truth)
        """
        # Step 1: Generate weights (if not provided)
        if weights is None:
            weights = self.generate_weights_sequence(T, mode=weights_mode)

        # Step 2: Generate latent sequence
        z = np.zeros((T, self.z_dim))

        # Initialize first `lag` time steps
        for t in range(self.lag):
            z[t] = self.rng.randn(self.z_dim) * 0.5

        # Generate subsequent time steps
        for t in range(self.lag, T):
            z_history = z[t - self.lag:t]  # [lag, z_dim]

            # Weighted combination of expert transitions
            z_mean = np.zeros(self.z_dim)
            for k in range(self.n_experts):
                z_mean += weights[t, k] * self.transition_expert_k(z_history, k)

            # Add noise
            z[t] = z_mean + self.rng.randn(self.z_dim) * noise_std

        # Step 3: Generate observations
        x = np.array([self.mixing_function(z_t) for z_t in z])

        return x, z, weights

    def generate_dataset(
        self,
        n_sequences: int,
        T: int,
        weights_modes: Optional[List[str]] = None,
        noise_std: float = 0.1
    ) -> dict:
        """
        Generate training dataset

        Args:
            n_sequences: Number of sequences
            T: Length of each sequence
            weights_modes: List of weight generation modes to cycle through
            noise_std: Transition noise std

        Returns:
            dict with keys: 'x', 'z', 'weights'
        """
        if weights_modes is None:
            weights_modes = ['smooth_transition', 'oscillation', 'cyclic', 'random_smooth']

        all_x, all_z, all_weights = [], [], []

        for i in range(n_sequences):
            mode = weights_modes[i % len(weights_modes)]
            x, z, w = self.generate_sequence(T, weights_mode=mode, noise_std=noise_std)
            all_x.append(x)
            all_z.append(z)
            all_weights.append(w)

        return {
            'x': np.stack(all_x),           # [N, T, x_dim]
            'z': np.stack(all_z),           # [N, T, z_dim]
            'weights': np.stack(all_weights) # [N, T, K]
        }

    def save_parameters(self, path: str):
        """Save generator parameters for reproducibility"""
        np.savez(
            path,
            transition_matrices=np.array(self.transition_matrices),
            mixing_matrices=np.array(self.mixing_matrices, dtype=object),
            z_dim=self.z_dim,
            x_dim=self.x_dim,
            n_experts=self.n_experts,
            lag=self.lag
        )


class TriangleVisualizer:
    """
    Visualizer for K=3: weights <-> point in triangle (bijection via barycentric coordinates)
    """

    def __init__(self, radius: float = 2.0):
        self.n_experts = 3
        angles = np.array([np.pi/2, np.pi/2 + 2*np.pi/3, np.pi/2 + 4*np.pi/3])
        self.cores = radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)
        self.colors = np.array([[1, 0, 0], [0, 0.7, 0], [0, 0, 1]])  # RGB

    def weights_to_coords(self, weights: np.ndarray) -> np.ndarray:
        """
        Barycentric coordinates: weights -> point in triangle
        This is a bijection!

        Args:
            weights: [..., 3] weights summing to 1

        Returns:
            [..., 2] coordinates in triangle
        """
        return np.asarray(weights) @ self.cores

    def coords_to_weights(self, coords: np.ndarray) -> np.ndarray:
        """
        Inverse mapping: point in triangle -> weights

        Args:
            coords: [2] coordinates

        Returns:
            [3] weights
        """
        # Solve: coords = weights @ cores, sum(weights) = 1
        A = np.vstack([self.cores.T, np.ones(3)])
        b = np.concatenate([coords, [1]])
        return np.linalg.solve(A, b)

    def weights_to_color(self, weights: np.ndarray) -> np.ndarray:
        """Map weights to RGB color"""
        return np.asarray(weights) @ self.colors

    def plot_space(self, ax=None, resolution: int = 30):
        """
        Plot the triangle space with color gradient

        Args:
            ax: Matplotlib axis (creates new if None)
            resolution: Grid resolution for background

        Returns:
            ax: Matplotlib axis
        """
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 8))

        # Fill background with color gradient
        points, colors = [], []
        for i in range(resolution + 1):
            for j in range(resolution + 1 - i):
                k = resolution - i - j
                w = np.array([i, j, k]) / resolution
                points.append(self.weights_to_coords(w))
                colors.append(self.weights_to_color(w))

        points = np.array(points)
        ax.scatter(points[:, 0], points[:, 1], c=colors, s=50, alpha=0.5)

        # Triangle boundary
        hull = np.vstack([self.cores, self.cores[0]])
        ax.plot(hull[:, 0], hull[:, 1], 'k-', lw=2)

        # Expert cores (vertices)
        for k in range(3):
            ax.scatter(*self.cores[k], c=[self.colors[k]], s=400, marker='*',
                      edgecolors='black', lw=2, zorder=20)
            label_pos = self.cores[k] * 1.2
            ax.annotate(f'E{k}\n(w{k}=1)', label_pos, ha='center', va='center',
                       fontsize=11, fontweight='bold')

        ax.set_aspect('equal')
        ax.axis('off')
        return ax

    def plot_trajectory(
        self,
        weights_seq: np.ndarray,
        ax=None,
        label: str = '',
        show_points: bool = True,
        alpha: float = 0.8,
        linewidth: float = 2.0
    ):
        """
        Plot trajectory of weights sequence

        Args:
            weights_seq: [T, 3] weight sequence
            ax: Matplotlib axis
            label: Label prefix for legend
            show_points: Whether to show individual points
            alpha: Line alpha
            linewidth: Line width

        Returns:
            ax: Matplotlib axis
            coords: [T, 2] coordinates
        """
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 8))
            self.plot_space(ax)

        coords = self.weights_to_coords(weights_seq)
        colors = self.weights_to_color(weights_seq)
        T = len(coords)

        # Trajectory lines
        for i in range(T - 1):
            ax.plot(coords[i:i+2, 0], coords[i:i+2, 1],
                   c=colors[i], lw=linewidth, alpha=alpha)

        if show_points:
            ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=15,
                      edgecolors='white', linewidths=0.3, zorder=10)

        # Start and end markers
        ax.scatter(*coords[0], c='lime', s=200, marker='o',
                  edgecolors='black', lw=2, zorder=25, label=f'{label} Start')
        ax.scatter(*coords[-1], c='red', s=200, marker='s',
                  edgecolors='black', lw=2, zorder=25, label=f'{label} End')

        return ax, coords

    def compare_trajectories(
        self,
        weights_true: np.ndarray,
        weights_pred: np.ndarray,
        title: str = ''
    ):
        """
        Compare ground truth and predicted weight trajectories

        Args:
            weights_true: [T, 3] ground truth weights
            weights_pred: [T, 3] predicted weights
            title: Figure title

        Returns:
            fig: Matplotlib figure
        """
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Left: Ground Truth
        self.plot_space(axes[0])
        self.plot_trajectory(weights_true, axes[0], label='GT')
        axes[0].set_title('Ground Truth Weights')
        axes[0].legend()

        # Middle: Predicted
        self.plot_space(axes[1])
        self.plot_trajectory(weights_pred, axes[1], label='Pred')
        axes[1].set_title('Predicted Weights')
        axes[1].legend()

        # Right: Overlay comparison
        self.plot_space(axes[2])
        coords_true = self.weights_to_coords(weights_true)
        coords_pred = self.weights_to_coords(weights_pred)
        axes[2].plot(coords_true[:, 0], coords_true[:, 1],
                    'g-', lw=2, alpha=0.7, label='GT')
        axes[2].plot(coords_pred[:, 0], coords_pred[:, 1],
                    'b--', lw=2, alpha=0.7, label='Pred')
        axes[2].legend()
        axes[2].set_title('Comparison')

        fig.suptitle(title, fontsize=14)
        plt.tight_layout()
        return fig

    def plot_weight_timeseries(
        self,
        weights_true: np.ndarray,
        weights_pred: Optional[np.ndarray] = None,
        title: str = ''
    ):
        """
        Plot weights as time series

        Args:
            weights_true: [T, 3] ground truth weights
            weights_pred: [T, 3] predicted weights (optional)
            title: Figure title

        Returns:
            fig: Matplotlib figure
        """
        import matplotlib.pyplot as plt

        T = len(weights_true)
        fig, axes = plt.subplots(3, 1, figsize=(12, 6), sharex=True)

        colors = ['red', 'green', 'blue']
        labels = ['E0', 'E1', 'E2']

        for k in range(3):
            axes[k].plot(range(T), weights_true[:, k],
                        c=colors[k], lw=2, label=f'{labels[k]} (GT)')
            if weights_pred is not None:
                axes[k].plot(range(T), weights_pred[:, k],
                            c=colors[k], lw=2, ls='--', alpha=0.7,
                            label=f'{labels[k]} (Pred)')
            axes[k].set_ylabel(f'w_{k}')
            axes[k].set_ylim(-0.05, 1.05)
            axes[k].legend(loc='upper right')
            axes[k].grid(True, alpha=0.3)

        axes[-1].set_xlabel('Time step')
        fig.suptitle(title, fontsize=14)
        plt.tight_layout()
        return fig


def compute_weight_metrics(
    weights_true: np.ndarray,
    weights_pred: np.ndarray
) -> dict:
    """
    Compute metrics for weight prediction quality

    Args:
        weights_true: [T, K] or [N, T, K] ground truth
        weights_pred: [T, K] or [N, T, K] predictions

    Returns:
        dict of metrics
    """
    # Flatten if needed
    if weights_true.ndim == 3:
        weights_true = weights_true.reshape(-1, weights_true.shape[-1])
        weights_pred = weights_pred.reshape(-1, weights_pred.shape[-1])

    # MSE
    mse = np.mean((weights_true - weights_pred) ** 2)

    # MAE
    mae = np.mean(np.abs(weights_true - weights_pred))

    # Cosine similarity
    norm_true = np.linalg.norm(weights_true, axis=-1, keepdims=True)
    norm_pred = np.linalg.norm(weights_pred, axis=-1, keepdims=True)
    cosine = np.mean(np.sum(weights_true * weights_pred, axis=-1) /
                     (norm_true.squeeze() * norm_pred.squeeze() + 1e-8))

    # KL divergence (treating as probability distributions)
    eps = 1e-8
    kl = np.mean(np.sum(weights_true * np.log((weights_true + eps) / (weights_pred + eps)), axis=-1))

    # Jensen-Shannon divergence
    m = 0.5 * (weights_true + weights_pred)
    js = 0.5 * np.mean(np.sum(weights_true * np.log((weights_true + eps) / (m + eps)), axis=-1) +
                       np.sum(weights_pred * np.log((weights_pred + eps) / (m + eps)), axis=-1))

    return {
        'mse': float(mse),
        'mae': float(mae),
        'cosine_similarity': float(cosine),
        'kl_divergence': float(kl),
        'js_divergence': float(js)
    }


# Demo and test
if __name__ == '__main__':
    import matplotlib.pyplot as plt
    import os

    # Create output directory
    output_dir = 'moe_demo_output'
    os.makedirs(output_dir, exist_ok=True)

    # 1. Initialize generator
    generator = MoEDataGenerator(
        z_dim=3,
        x_dim=10,
        n_experts=3,
        lag=1,
        seed=42
    )

    # 2. Generate data with different modes
    T = 200
    modes = ['smooth_transition', 'oscillation', 'cyclic', 'random_smooth']

    for mode in modes:
        print(f"\nGenerating data with mode: {mode}")
        x, z, weights_true = generator.generate_sequence(T, weights_mode=mode)

        print(f"  x shape: {x.shape}")
        print(f"  z shape: {z.shape}")
        print(f"  weights shape: {weights_true.shape}")

        # 3. Visualize weights trajectory
        viz = TriangleVisualizer()

        fig, ax = plt.subplots(figsize=(8, 8))
        viz.plot_space(ax)
        viz.plot_trajectory(weights_true, ax, label='GT')
        ax.set_title(f'Ground Truth Mechanism Trajectory ({mode})')
        ax.legend()
        plt.savefig(os.path.join(output_dir, f'trajectory_{mode}.png'),
                   dpi=150, bbox_inches='tight')
        plt.close()

        # 4. Simulate noisy prediction
        noise = np.random.randn(*weights_true.shape) * 0.1
        weights_pred = weights_true + noise
        weights_pred = np.exp(weights_pred)
        weights_pred = weights_pred / weights_pred.sum(axis=1, keepdims=True)

        # 5. Compare trajectories
        fig = viz.compare_trajectories(
            weights_true, weights_pred,
            title=f'GT vs Predicted Weights ({mode})'
        )
        plt.savefig(os.path.join(output_dir, f'comparison_{mode}.png'),
                   dpi=150, bbox_inches='tight')
        plt.close()

        # 6. Plot time series
        fig = viz.plot_weight_timeseries(
            weights_true, weights_pred,
            title=f'Weight Time Series ({mode})'
        )
        plt.savefig(os.path.join(output_dir, f'timeseries_{mode}.png'),
                   dpi=150, bbox_inches='tight')
        plt.close()

        # 7. Compute metrics
        metrics = compute_weight_metrics(weights_true, weights_pred)
        print(f"  Metrics: {metrics}")

    # 8. Generate full dataset
    print("\nGenerating full dataset...")
    dataset = generator.generate_dataset(
        n_sequences=100,
        T=200,
        weights_modes=modes
    )

    print(f"Dataset shapes:")
    print(f"  x: {dataset['x'].shape}")
    print(f"  z: {dataset['z'].shape}")
    print(f"  weights: {dataset['weights'].shape}")

    print(f"\nDemo outputs saved to: {output_dir}/")
