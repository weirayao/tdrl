"""
MoE-CRL: Mixture of Experts Causal Representation Learning

Correct Design:
1. Training: Each expert is trained independently on its corresponding domain
2. Inference: Linear solver finds optimal weights to combine expert reconstructions

Key insight:
- Experts are NOT trained jointly
- Gate is a linear solver (not a neural network)
- weights = argmin_w ||x - Σ w_k * x_k||² s.t. w on simplex
"""

import torch
import numpy as np
import torch.nn as nn
import pytorch_lightning as pl
import torch.distributions as D
from torch.nn import functional as F
from scipy.optimize import minimize

from .components.beta import BetaVAE_MLP
from .components.mlp import NLayerLeakyMLP
from .metrics.correlation import compute_mcc


class ExpertTransitionPrior(nn.Module):
    """
    Single Expert Transition Prior

    p(z_t | z_{t-L:t-1}) = N(z_t | f(z_history), sigma)

    Each expert learns transitions for ONE specific mechanism/domain.
    """

    def __init__(
        self,
        lags: int,
        latent_size: int,
        hidden_dim: int = 64,
        num_layers: int = 3
    ):
        super().__init__()
        self.L = lags
        self.latent_size = latent_size

        # Transition network for this expert
        self.transition_nets = nn.ModuleList([
            NLayerLeakyMLP(
                in_features=lags * latent_size + 1,
                out_features=1,
                num_layers=num_layers,
                hidden_dim=hidden_dim
            ) for _ in range(latent_size)
        ])

        # Learnable log variance for this expert
        self.log_var = nn.Parameter(torch.randn(latent_size) * 0.1 - 1.0)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Compute transition prior residuals

        Args:
            x: [BS, T, D] latent sequence

        Returns:
            residuals: [BS, T-L, D] normalized transition residuals
            log_abs_det_jacobian: [BS] log determinant
        """
        batch_size, length, input_dim = x.shape

        # Unfold to get (current, history) pairs
        x = x.unfold(dimension=1, size=self.L + 1, step=1)
        x = torch.swapaxes(x, 2, 3)  # [BS, T-L, L+1, D]

        x = x.reshape(-1, self.L + 1, input_dim)  # [BS*(T-L), L+1, D]
        xx, yy = x[:, -1:], x[:, :-1]  # current, history
        yy = yy.reshape(-1, self.L * input_dim)  # [BS*(T-L), L*D]

        # Compute residuals
        residuals = []
        for i in range(input_dim):
            inputs = torch.cat((yy, xx[:, :, i]), dim=-1)
            residual = self.transition_nets[i](inputs)
            residuals.append(residual)

        residuals = torch.cat(residuals, dim=-1)  # [BS*(T-L), D]

        # Normalize by learned std
        std = torch.exp(0.5 * self.log_var)
        normalized_residuals = residuals / std

        # Reshape back
        normalized_residuals = normalized_residuals.reshape(batch_size, -1, input_dim)

        # Log determinant
        log_abs_det_jacobian = -0.5 * self.log_var.sum() * (length - self.L)
        log_abs_det_jacobian = log_abs_det_jacobian.expand(batch_size)

        return normalized_residuals, log_abs_det_jacobian


class SingleExpert(pl.LightningModule):
    """
    Single Expert for one mechanism/domain

    This is a standard VAE with transition prior, trained on data from ONE domain.
    """

    def __init__(
        self,
        input_dim: int,
        z_dim: int,
        lag: int,
        expert_id: int = 0,
        hidden_dim: int = 128,
        lr: float = 1e-4,
        beta: float = 0.0025,
        gamma: float = 0.0075,
        decoder_dist: str = 'gaussian',
        correlation: str = 'Pearson'
    ):
        super().__init__()
        self.save_hyperparameters()

        self.expert_id = expert_id
        self.z_dim = z_dim
        self.lag = lag
        self.input_dim = input_dim
        self.lr = lr
        self.beta = beta
        self.gamma = gamma
        self.correlation = correlation
        self.decoder_dist = decoder_dist

        # VAE Encoder/Decoder
        self.net = BetaVAE_MLP(
            input_dim=input_dim,
            z_dim=z_dim,
            hidden_dim=hidden_dim
        )

        # Transition Prior for this expert
        self.transition_prior = ExpertTransitionPrior(
            lags=lag,
            latent_size=z_dim,
            hidden_dim=hidden_dim
        )

        # Base distribution
        self.register_buffer('base_dist_mean', torch.zeros(self.z_dim))
        self.register_buffer('base_dist_var', torch.eye(self.z_dim))

    @property
    def base_dist(self):
        return D.MultivariateNormal(self.base_dist_mean, self.base_dist_var)

    def reconstruction_loss(self, x, x_recon, distribution):
        batch_size = x.size(0)
        if distribution == 'bernoulli':
            return F.binary_cross_entropy_with_logits(x_recon, x, reduction='sum') / batch_size
        elif distribution == 'gaussian':
            return F.mse_loss(x_recon, x, reduction='sum') / batch_size
        elif distribution == 'sigmoid_gaussian':
            x_recon = torch.sigmoid(x_recon)
            return F.mse_loss(x_recon, x, reduction='sum') / batch_size
        return F.mse_loss(x_recon, x, reduction='sum') / batch_size

    def encode(self, x: torch.Tensor) -> tuple:
        """Encode observations to latent"""
        batch_size, length, _ = x.shape
        x_flat = x.view(-1, self.input_dim)
        _, mus, logvars, zs = self.net(x_flat)
        mus = mus.reshape(batch_size, length, self.z_dim)
        logvars = logvars.reshape(batch_size, length, self.z_dim)
        zs = zs.reshape(batch_size, length, self.z_dim)
        return mus, logvars, zs

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent to observations"""
        batch_size, length, _ = z.shape
        z_flat = z.view(-1, self.z_dim)
        x_recon = self.net.decoder(z_flat)
        return x_recon.view(batch_size, length, self.input_dim)

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Full reconstruction: x -> z -> x_recon"""
        mus, _, _ = self.encode(x)
        return self.decode(mus)

    def forward(self, x: torch.Tensor):
        """Forward pass returning reconstruction"""
        return self.reconstruct(x)

    def training_step(self, batch, batch_idx):
        x = batch['x']
        batch_size, length, _ = x.shape
        x_flat = x.view(-1, self.input_dim)

        # Encode and decode
        x_recon, mus, logvars, zs = self.net(x_flat)

        # Reshape
        x_recon = x_recon.view(batch_size, length, self.input_dim)
        mus = mus.reshape(batch_size, length, self.z_dim)
        logvars = logvars.reshape(batch_size, length, self.z_dim)
        zs = zs.reshape(batch_size, length, self.z_dim)

        # Reconstruction loss
        recon_loss = self.reconstruction_loss(
            x[:, :self.lag], x_recon[:, :self.lag], self.decoder_dist
        ) + self.reconstruction_loss(
            x[:, self.lag:], x_recon[:, self.lag:], self.decoder_dist
        ) / (length - self.lag)

        # KLD for initial timesteps
        q_dist = D.Normal(mus, torch.exp(logvars / 2))
        log_qz = q_dist.log_prob(zs)

        p_dist = D.Normal(
            torch.zeros_like(mus[:, :self.lag]),
            torch.ones_like(logvars[:, :self.lag])
        )
        log_pz_normal = torch.sum(torch.sum(p_dist.log_prob(zs[:, :self.lag]), dim=-1), dim=-1)
        log_qz_normal = torch.sum(torch.sum(log_qz[:, :self.lag], dim=-1), dim=-1)
        kld_normal = (log_qz_normal - log_pz_normal).mean()

        # KLD for transition prior
        log_qz_trans = log_qz[:, self.lag:]
        residuals, logabsdet = self.transition_prior(zs)
        log_pz_trans = torch.sum(self.base_dist.log_prob(residuals), dim=1) + logabsdet
        kld_trans = (torch.sum(torch.sum(log_qz_trans, dim=-1), dim=-1) - log_pz_trans) / (length - self.lag)
        kld_trans = kld_trans.mean()

        # Total loss
        loss = recon_loss + self.beta * kld_normal + self.gamma * kld_trans

        self.log(f"expert{self.expert_id}_train_loss", loss)
        self.log(f"expert{self.expert_id}_recon_loss", recon_loss)
        self.log(f"expert{self.expert_id}_kld_normal", kld_normal)
        self.log(f"expert{self.expert_id}_kld_trans", kld_trans)

        return loss

    def validation_step(self, batch, batch_idx):
        x = batch['x']
        batch_size, length, _ = x.shape
        x_flat = x.view(-1, self.input_dim)

        # Encode and decode
        x_recon, mus, logvars, zs = self.net(x_flat)

        # Reshape
        x_recon = x_recon.view(batch_size, length, self.input_dim)
        mus = mus.reshape(batch_size, length, self.z_dim)
        logvars = logvars.reshape(batch_size, length, self.z_dim)
        zs = zs.reshape(batch_size, length, self.z_dim)

        # Losses
        recon_loss = self.reconstruction_loss(
            x[:, :self.lag], x_recon[:, :self.lag], self.decoder_dist
        ) + self.reconstruction_loss(
            x[:, self.lag:], x_recon[:, self.lag:], self.decoder_dist
        ) / (length - self.lag)

        q_dist = D.Normal(mus, torch.exp(logvars / 2))
        log_qz = q_dist.log_prob(zs)

        p_dist = D.Normal(
            torch.zeros_like(mus[:, :self.lag]),
            torch.ones_like(logvars[:, :self.lag])
        )
        log_pz_normal = torch.sum(torch.sum(p_dist.log_prob(zs[:, :self.lag]), dim=-1), dim=-1)
        log_qz_normal = torch.sum(torch.sum(log_qz[:, :self.lag], dim=-1), dim=-1)
        kld_normal = (log_qz_normal - log_pz_normal).mean()

        log_qz_trans = log_qz[:, self.lag:]
        residuals, logabsdet = self.transition_prior(zs)
        log_pz_trans = torch.sum(self.base_dist.log_prob(residuals), dim=1) + logabsdet
        kld_trans = (torch.sum(torch.sum(log_qz_trans, dim=-1), dim=-1) - log_pz_trans) / (length - self.lag)
        kld_trans = kld_trans.mean()

        loss = recon_loss + self.beta * kld_normal + self.gamma * kld_trans

        # Compute MCC if ground truth available
        if 'z' in batch:
            zt_recon = mus.view(-1, self.z_dim).T.detach().cpu().numpy()
            zt_true = batch['z'].view(-1, self.z_dim).T.detach().cpu().numpy()
            mcc = compute_mcc(zt_recon, zt_true, self.correlation)
            self.log(f"expert{self.expert_id}_val_mcc", mcc)

        self.log(f"expert{self.expert_id}_val_loss", loss)

        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.parameters()),
            lr=self.lr,
            betas=(0.9, 0.999),
            weight_decay=0.0001
        )


class LinearGate:
    """
    Linear Solver Gate for MoE inference

    Given K expert reconstructions, find optimal weights on simplex:
    weights = argmin_w ||x - Σ w_k * x_k||²
    s.t. w_k >= 0, Σ w_k = 1
    """

    def __init__(self, n_experts: int):
        self.n_experts = n_experts

    def solve(self, x: np.ndarray, expert_recons: list) -> np.ndarray:
        """
        Solve for optimal weights

        Args:
            x: [T, D] or [D] original observation
            expert_recons: list of K arrays, each [T, D] or [D]

        Returns:
            weights: [K] optimal weights on simplex
        """
        x_flat = x.flatten()
        X = np.stack([r.flatten() for r in expert_recons], axis=1)  # [T*D, K]

        # Objective: ||x - X @ w||²
        def objective(w):
            return np.sum((x_flat - X @ w) ** 2)

        # Constraints: simplex
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}  # sum = 1
        ]
        bounds = [(0, 1) for _ in range(self.n_experts)]  # w_k >= 0

        # Initial guess: uniform
        w0 = np.ones(self.n_experts) / self.n_experts

        # Solve
        result = minimize(
            objective,
            w0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )

        return result.x

    def solve_batch(self, x: np.ndarray, expert_recons: list) -> np.ndarray:
        """
        Solve for optimal weights for a batch

        Args:
            x: [BS, T, D] original observations
            expert_recons: list of K arrays, each [BS, T, D]

        Returns:
            weights: [BS, K] optimal weights
        """
        batch_size = x.shape[0]
        weights = np.zeros((batch_size, self.n_experts))

        for i in range(batch_size):
            recons_i = [r[i] for r in expert_recons]
            weights[i] = self.solve(x[i], recons_i)

        return weights


class MoEInference:
    """
    MoE-CRL Inference with trained experts and linear gate
    """

    def __init__(self, experts: list, device='cpu'):
        """
        Args:
            experts: list of K trained SingleExpert models
        """
        self.experts = experts
        self.n_experts = len(experts)
        self.gate = LinearGate(self.n_experts)
        self.device = device

        for expert in self.experts:
            expert.to(device)
            expert.eval()

    def infer(self, x: torch.Tensor) -> tuple:
        """
        Inference: reconstruct x and find optimal weights

        Args:
            x: [BS, T, D] observations

        Returns:
            x_recon: [BS, T, D] combined reconstruction
            weights: [BS, K] optimal weights
            expert_recons: list of K [BS, T, D] individual reconstructions
        """
        x = x.to(self.device)

        # Get reconstruction from each expert
        expert_recons = []
        with torch.no_grad():
            for expert in self.experts:
                recon = expert.reconstruct(x)
                expert_recons.append(recon)

        # Convert to numpy for linear solver
        x_np = x.cpu().numpy()
        recons_np = [r.cpu().numpy() for r in expert_recons]

        # Solve for weights
        weights = self.gate.solve_batch(x_np, recons_np)

        # Combine reconstructions
        weights_torch = torch.tensor(weights, dtype=torch.float32, device=self.device)
        x_recon = torch.zeros_like(x)
        for k, recon in enumerate(expert_recons):
            x_recon += weights_torch[:, k:k+1, None] * recon

        return x_recon, weights, expert_recons

    def get_latents(self, x: torch.Tensor) -> tuple:
        """
        Get latent representations from all experts

        Args:
            x: [BS, T, D] observations

        Returns:
            latents: list of K [BS, T, z_dim] latent sequences
            weights: [BS, K] optimal weights
        """
        x = x.to(self.device)

        latents = []
        expert_recons = []
        with torch.no_grad():
            for expert in self.experts:
                mus, _, _ = expert.encode(x)
                latents.append(mus)
                recon = expert.decode(mus)
                expert_recons.append(recon)

        # Solve for weights
        x_np = x.cpu().numpy()
        recons_np = [r.cpu().numpy() for r in expert_recons]
        weights = self.gate.solve_batch(x_np, recons_np)

        return latents, weights
