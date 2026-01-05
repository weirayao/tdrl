"""
MoE-CRL: Mixture of Experts Causal Representation Learning

Model architecture following TDRL's design with MoE prior.

Key components:
1. VAE Encoder: x_t -> z_t
2. Weight Predictor: (z_t, z_history) -> weights_pred
3. MoE Transition Prior: weighted combination of expert priors
4. Decoder: z_t -> x_recon
"""

import torch
import numpy as np
import torch.nn as nn
import pytorch_lightning as pl
import torch.distributions as D
from torch.nn import functional as F

from .components.beta import BetaVAE_MLP
from .components.mlp import MLPEncoder, MLPDecoder, NLayerLeakyMLP
from .components.base import GroupLinearLayer
from .metrics.correlation import compute_mcc


class MoETransitionPrior(nn.Module):
    """
    Mixture of Experts Transition Prior

    p(z_t | z_{t-L:t-1}) = sum_k w_k * N(z_t | f_k(z_history), sigma_k)

    Each expert k has:
    - Distinct transition function f_k
    - Expert-specific noise variance sigma_k (for identifiability)
    """

    def __init__(
        self,
        lags: int,
        latent_size: int,
        n_experts: int = 3,
        hidden_dim: int = 64,
        num_layers: int = 3
    ):
        super().__init__()
        self.L = lags
        self.latent_size = latent_size
        self.n_experts = n_experts

        # Expert-specific transition networks
        # Each expert: (z_history, z_t) -> residual
        self.experts = nn.ModuleList([
            nn.ModuleList([
                NLayerLeakyMLP(
                    in_features=lags * latent_size + 1,
                    out_features=1,
                    num_layers=num_layers,
                    hidden_dim=hidden_dim
                ) for _ in range(latent_size)
            ]) for _ in range(n_experts)
        ])

        # Expert-specific log noise variance (learnable, for identifiability)
        # Shape: [n_experts, latent_size]
        self.expert_log_var = nn.Parameter(
            torch.randn(n_experts, latent_size) * 0.1 - 1.0
        )

    def forward(
        self,
        x: torch.Tensor,
        weights: torch.Tensor
    ) -> tuple:
        """
        Compute MoE transition prior

        Args:
            x: [BS, T, D] latent sequence
            weights: [BS, T, K] or [BS, K] mechanism weights

        Returns:
            residuals: [BS, T-L, D] transition residuals
            log_abs_det_jacobian: [BS] log determinant
        """
        batch_size, length, input_dim = x.shape

        # Unfold to get (current, history) pairs
        x = x.unfold(dimension=1, size=self.L + 1, step=1)
        x = torch.swapaxes(x, 2, 3)  # [BS, T-L, L+1, D]

        x = x.reshape(-1, self.L + 1, input_dim)  # [BS*(T-L), L+1, D]
        xx, yy = x[:, -1:], x[:, :-1]  # current, history
        yy = yy.reshape(-1, self.L * input_dim)  # [BS*(T-L), L*D]

        # Handle weights shape
        if weights.dim() == 3:
            # [BS, T, K] -> [BS, T-L, K] (use weights for current timesteps)
            weights = weights[:, self.L:, :]
            weights = weights.reshape(-1, self.n_experts)  # [BS*(T-L), K]
        else:
            # [BS, K] -> broadcast to [BS*(T-L), K]
            weights = weights.unsqueeze(1).expand(-1, length - self.L, -1)
            weights = weights.reshape(-1, self.n_experts)

        # Compute weighted residuals from all experts
        all_residuals = []
        all_log_vars = []

        for k in range(self.n_experts):
            expert_residuals = []
            for i in range(input_dim):
                inputs = torch.cat((yy, xx[:, :, i]), dim=-1)
                residual = self.experts[k][i](inputs)
                expert_residuals.append(residual)

            expert_residuals = torch.cat(expert_residuals, dim=-1)  # [BS*(T-L), D]
            all_residuals.append(expert_residuals)

            # Expert-specific variance
            log_var = self.expert_log_var[k].unsqueeze(0)  # [1, D]
            all_log_vars.append(log_var)

        # Stack expert outputs
        all_residuals = torch.stack(all_residuals, dim=1)  # [BS*(T-L), K, D]
        all_log_vars = torch.stack(all_log_vars, dim=0)  # [K, D]

        # Weighted combination of residuals
        weights_expanded = weights.unsqueeze(-1)  # [BS*(T-L), K, 1]
        weighted_residuals = (all_residuals * weights_expanded).sum(dim=1)  # [BS*(T-L), D]

        # Weighted combination of variances (for identifiability)
        # sigma^2 = sum_k w_k * sigma_k^2
        expert_vars = torch.exp(all_log_vars)  # [K, D]
        weighted_var = torch.matmul(weights, expert_vars)  # [BS*(T-L), D]
        weighted_log_var = torch.log(weighted_var + 1e-8)

        # Normalize residuals by weighted std
        weighted_std = torch.sqrt(weighted_var + 1e-8)
        normalized_residuals = weighted_residuals / weighted_std

        # Reshape back
        normalized_residuals = normalized_residuals.reshape(batch_size, -1, input_dim)

        # Log determinant (from variance normalization)
        log_abs_det_jacobian = -0.5 * weighted_log_var.sum(dim=-1)
        log_abs_det_jacobian = log_abs_det_jacobian.reshape(batch_size, -1).sum(dim=-1)

        return normalized_residuals, log_abs_det_jacobian


class WeightPredictor(nn.Module):
    """
    Predicts mechanism weights from latent states

    weights_pred = softmax(MLP(z_t, z_history))
    """

    def __init__(
        self,
        latent_size: int,
        lags: int,
        n_experts: int = 3,
        hidden_dim: int = 64,
        num_layers: int = 2
    ):
        super().__init__()
        self.latent_size = latent_size
        self.lags = lags
        self.n_experts = n_experts

        # MLP: (z_t, z_history) -> logits
        input_dim = latent_size * (lags + 1)
        self.mlp = NLayerLeakyMLP(
            in_features=input_dim,
            out_features=n_experts,
            num_layers=num_layers,
            hidden_dim=hidden_dim
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Predict weights from latent sequence

        Args:
            z: [BS, T, D] latent sequence

        Returns:
            weights: [BS, T-L, K] predicted weights (on simplex)
        """
        batch_size, length, latent_dim = z.shape

        # Unfold to get (current, history) pairs
        z_unfolded = z.unfold(dimension=1, size=self.lags + 1, step=1)
        z_unfolded = torch.swapaxes(z_unfolded, 2, 3)  # [BS, T-L, L+1, D]

        # Flatten history + current
        z_flat = z_unfolded.reshape(batch_size, -1, (self.lags + 1) * latent_dim)

        # Predict logits and apply softmax
        logits = self.mlp(z_flat)  # [BS, T-L, K]
        weights = F.softmax(logits, dim=-1)

        return weights


class MoEProcess(pl.LightningModule):
    """
    MoE-CRL: Mixture of Experts Causal Representation Learning

    Architecture:
    1. Encoder: x_t -> (mu, logvar) -> z_t
    2. Weight Predictor: (z_t, z_history) -> weights
    3. MoE Transition Prior: p(z_t | z_history, weights)
    4. Decoder: z_t -> x_recon

    Training:
    - ELBO loss with MoE prior
    - Optional weight supervision (if ground truth available)
    """

    def __init__(
        self,
        input_dim: int,
        length: int,
        z_dim: int,
        lag: int,
        n_experts: int = 3,
        hidden_dim: int = 128,
        lr: float = 1e-4,
        beta: float = 0.0025,
        gamma: float = 0.0075,
        weight_supervision: float = 0.0,  # Weight for supervised loss
        decoder_dist: str = 'gaussian',
        correlation: str = 'Pearson'
    ):
        """
        Args:
            input_dim: Observation dimension
            length: Sequence length
            z_dim: Latent dimension
            lag: Temporal lag
            n_experts: Number of experts (K=3 for visualization)
            hidden_dim: Hidden dimension for networks
            lr: Learning rate
            beta: KLD weight for initial timesteps
            gamma: KLD weight for transition prior
            weight_supervision: Weight for supervised weight prediction loss
            decoder_dist: Decoder distribution type
            correlation: Correlation type for MCC
        """
        super().__init__()
        self.save_hyperparameters()

        self.z_dim = z_dim
        self.lag = lag
        self.input_dim = input_dim
        self.n_experts = n_experts
        self.lr = lr
        self.length = length
        self.beta = beta
        self.gamma = gamma
        self.weight_supervision = weight_supervision
        self.correlation = correlation
        self.decoder_dist = decoder_dist

        # VAE Encoder/Decoder
        self.net = BetaVAE_MLP(
            input_dim=input_dim,
            z_dim=z_dim,
            hidden_dim=hidden_dim
        )

        # Weight Predictor
        self.weight_predictor = WeightPredictor(
            latent_size=z_dim,
            lags=lag,
            n_experts=n_experts,
            hidden_dim=hidden_dim
        )

        # MoE Transition Prior
        self.transition_prior = MoETransitionPrior(
            lags=lag,
            latent_size=z_dim,
            n_experts=n_experts,
            hidden_dim=hidden_dim
        )

        # Base distribution for residuals
        self.register_buffer('base_dist_mean', torch.zeros(self.z_dim))
        self.register_buffer('base_dist_var', torch.eye(self.z_dim))

    @property
    def base_dist(self):
        return D.MultivariateNormal(self.base_dist_mean, self.base_dist_var)

    def reparameterize(self, mean, logvar, random_sampling=True):
        if random_sampling:
            eps = torch.randn_like(logvar)
            std = torch.exp(0.5 * logvar)
            return mean + eps * std
        return mean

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

    def forward(self, batch):
        x = batch['x']
        batch_size, length, _ = x.shape
        x_flat = x.view(-1, self.input_dim)

        # Encode
        _, mus, logvars, zs = self.net(x_flat)

        # Reshape to sequence
        zs = zs.reshape(batch_size, length, self.z_dim)
        mus = mus.reshape(batch_size, length, self.z_dim)
        logvars = logvars.reshape(batch_size, length, self.z_dim)

        # Predict weights
        weights_pred = self.weight_predictor(zs)  # [BS, T-L, K]

        return zs, mus, logvars, weights_pred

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

        # Predict weights from latents
        weights_pred = self.weight_predictor(zs)  # [BS, T-L, K]

        # Reconstruction loss
        recon_loss = self.reconstruction_loss(
            x[:, :self.lag], x_recon[:, :self.lag], self.decoder_dist
        ) + self.reconstruction_loss(
            x[:, self.lag:], x_recon[:, self.lag:], self.decoder_dist
        ) / (length - self.lag)

        # KLD for initial timesteps (standard normal prior)
        q_dist = D.Normal(mus, torch.exp(logvars / 2))
        log_qz = q_dist.log_prob(zs)

        p_dist = D.Normal(
            torch.zeros_like(mus[:, :self.lag]),
            torch.ones_like(logvars[:, :self.lag])
        )
        log_pz_normal = torch.sum(torch.sum(p_dist.log_prob(zs[:, :self.lag]), dim=-1), dim=-1)
        log_qz_normal = torch.sum(torch.sum(log_qz[:, :self.lag], dim=-1), dim=-1)
        kld_normal = (log_qz_normal - log_pz_normal).mean()

        # KLD for transition prior (MoE)
        # Pad weights for full sequence
        weights_full = torch.zeros(batch_size, length, self.n_experts, device=x.device)
        weights_full[:, :self.lag, :] = 1.0 / self.n_experts  # Uniform for initial
        weights_full[:, self.lag:, :] = weights_pred

        log_qz_trans = log_qz[:, self.lag:]
        residuals, logabsdet = self.transition_prior(zs, weights_full)
        log_pz_trans = torch.sum(self.base_dist.log_prob(residuals), dim=1) + logabsdet
        kld_trans = (torch.sum(torch.sum(log_qz_trans, dim=-1), dim=-1) - log_pz_trans) / (length - self.lag)
        kld_trans = kld_trans.mean()

        # Total loss
        loss = recon_loss + self.beta * kld_normal + self.gamma * kld_trans

        # Optional weight supervision
        if self.weight_supervision > 0 and 'weights' in batch:
            weights_true = batch['weights'][:, self.lag:, :]
            weight_loss = F.mse_loss(weights_pred, weights_true)
            loss = loss + self.weight_supervision * weight_loss
            self.log("train_weight_loss", weight_loss)

        self.log("train_elbo_loss", loss)
        self.log("train_recon_loss", recon_loss)
        self.log("train_kld_normal", kld_normal)
        self.log("train_kld_trans", kld_trans)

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

        # Predict weights
        weights_pred = self.weight_predictor(zs)

        # Compute losses (same as training)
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

        weights_full = torch.zeros(batch_size, length, self.n_experts, device=x.device)
        weights_full[:, :self.lag, :] = 1.0 / self.n_experts
        weights_full[:, self.lag:, :] = weights_pred

        log_qz_trans = log_qz[:, self.lag:]
        residuals, logabsdet = self.transition_prior(zs, weights_full)
        log_pz_trans = torch.sum(self.base_dist.log_prob(residuals), dim=1) + logabsdet
        kld_trans = (torch.sum(torch.sum(log_qz_trans, dim=-1), dim=-1) - log_pz_trans) / (length - self.lag)
        kld_trans = kld_trans.mean()

        loss = recon_loss + self.beta * kld_normal + self.gamma * kld_trans

        # Compute MCC if ground truth available
        if 'z' in batch:
            zt_recon = mus.view(-1, self.z_dim).T.detach().cpu().numpy()
            zt_true = batch['z'].view(-1, self.z_dim).T.detach().cpu().numpy()
            mcc = compute_mcc(zt_recon, zt_true, self.correlation)
            self.log("val_mcc", mcc)

        # Weight prediction accuracy
        if 'weights' in batch:
            weights_true = batch['weights'][:, self.lag:, :]
            weight_mse = F.mse_loss(weights_pred, weights_true)
            self.log("val_weight_mse", weight_mse)

        self.log("val_elbo_loss", loss)
        self.log("val_recon_loss", recon_loss)
        self.log("val_kld_normal", kld_normal)
        self.log("val_kld_trans", kld_trans)

        return loss

    def predict_weights(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict mechanism weights from observations

        Args:
            x: [BS, T, x_dim] observations

        Returns:
            weights: [BS, T-L, K] predicted weights
        """
        self.eval()
        with torch.no_grad():
            batch_size, length, _ = x.shape
            x_flat = x.view(-1, self.input_dim)
            _, mus, _, _ = self.net(x_flat)
            zs = mus.reshape(batch_size, length, self.z_dim)
            weights = self.weight_predictor(zs)
        return weights

    def configure_optimizers(self):
        return torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.parameters()),
            lr=self.lr,
            betas=(0.9, 0.999),
            weight_decay=0.0001
        )
