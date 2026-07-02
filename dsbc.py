from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, random_split


class NpzNoiseDataset(Dataset):
    """Vector-observation dataset for DSBC.

    Expected NPZ keys:
    - ``obs``: [N, obs_dim]
    - ``noise``: [N, noise_dim] or [N, chunk, dim]
    """

    def __init__(self, path: str | Path):
        arrays = np.load(path)
        if "obs" not in arrays or "noise" not in arrays:
            raise KeyError("dataset must contain 'obs' and 'noise' arrays")
        obs = arrays["obs"].astype(np.float32)
        noise = arrays["noise"].astype(np.float32)
        self.obs = torch.from_numpy(obs.reshape(obs.shape[0], -1))
        self.noise = torch.from_numpy(noise.reshape(noise.shape[0], -1))

    def __len__(self) -> int:
        return self.obs.shape[0]

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        return self.obs[idx], self.noise[idx]


class GaussianNoisePolicy(nn.Module):
    """Small MLP Gaussian policy for DSBC noise prediction."""

    def __init__(
        self,
        obs_dim: int,
        noise_dim: int,
        hidden_dims: tuple[int, ...] = (128, 128, 128),
        learn_std: bool = True,
        log_std_bounds: tuple[float, float] = (-5.0, 2.0),
    ):
        super().__init__()
        layers: list[nn.Module] = []
        last_dim = obs_dim
        for hidden_dim in hidden_dims:
            layers += [nn.Linear(last_dim, hidden_dim), nn.ReLU()]
            last_dim = hidden_dim
        self.trunk = nn.Sequential(*layers)
        self.mean = nn.Linear(last_dim, noise_dim)
        self.learn_std = learn_std
        self.log_std_bounds = log_std_bounds
        if learn_std:
            self.log_std = nn.Linear(last_dim, noise_dim)
        else:
            self.register_buffer("fixed_log_std", torch.zeros(noise_dim))

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        h = self.trunk(obs)
        mean = self.mean(h)
        if self.learn_std:
            lo, hi = self.log_std_bounds
            log_std = self.log_std(h).clamp(lo, hi)
        else:
            log_std = self.fixed_log_std.expand_as(mean)
        return mean, log_std

    def nll(self, obs: Tensor, target_noise: Tensor) -> Tensor:
        mean, log_std = self(obs)
        var = torch.exp(2.0 * log_std)
        nll = 0.5 * ((target_noise - mean) ** 2 / var + 2.0 * log_std + np.log(2.0 * np.pi))
        return nll.sum(dim=-1).mean()

    @torch.no_grad()
    def act_mean(self, obs: Tensor) -> Tensor:
        return self(obs)[0]


@dataclass
class TrainResult:
    model: GaussianNoisePolicy
    train_loss: list[float]
    val_loss: list[float]


def train_dsbc(
    dataset: Dataset,
    *,
    hidden_dims: tuple[int, ...] = (128, 128, 128),
    batch_size: int = 128,
    steps: int = 12_500,
    lr: float = 1e-4,
    val_fraction: float = 0.1,
    device: str = "cpu",
    loss_type: str = "nll",
    learn_std: bool = True,
    zero_reg_coef: float = 0.0,
    seed: int = 0,
) -> TrainResult:
    """Train a DSBC noise policy on observation-noise pairs."""

    if len(dataset) < 2:
        raise ValueError("dataset must contain at least two samples")
    if loss_type not in {"nll", "mse"}:
        raise ValueError("loss_type must be 'nll' or 'mse'")

    generator = torch.Generator().manual_seed(seed)
    val_len = max(1, int(len(dataset) * val_fraction))
    train_len = len(dataset) - val_len
    train_set, val_set = random_split(dataset, [train_len, val_len], generator=generator)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, drop_last=False)

    obs0, noise0 = dataset[0]
    model = GaussianNoisePolicy(
        obs_dim=obs0.numel(),
        noise_dim=noise0.numel(),
        hidden_dims=hidden_dims,
        learn_std=learn_std,
    ).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr)

    train_losses: list[float] = []
    val_losses: list[float] = []
    loader_iter = iter(train_loader)
    for step in range(steps):
        try:
            obs, noise = next(loader_iter)
        except StopIteration:
            loader_iter = iter(train_loader)
            obs, noise = next(loader_iter)
        obs = obs.to(device)
        noise = noise.to(device)
        if loss_type == "nll":
            loss = model.nll(obs, noise)
        else:
            pred = model.act_mean(obs)
            loss = torch.mean((pred - noise) ** 2)
        if zero_reg_coef:
            pred = model.act_mean(obs)
            loss = loss + zero_reg_coef * torch.mean(pred**2)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()

        if step == 0 or (step + 1) % 100 == 0 or step + 1 == steps:
            train_losses.append(float(loss.detach().cpu()))
            val_losses.append(evaluate_loss(model, val_loader, device=device, loss_type=loss_type))

    return TrainResult(model=model, train_loss=train_losses, val_loss=val_losses)


@torch.no_grad()
def evaluate_loss(
    model: GaussianNoisePolicy,
    loader: DataLoader,
    *,
    device: str,
    loss_type: str,
) -> float:
    model.eval()
    losses: list[float] = []
    for obs, noise in loader:
        obs = obs.to(device)
        noise = noise.to(device)
        if loss_type == "nll":
            loss = model.nll(obs, noise)
        else:
            pred = model.act_mean(obs)
            loss = torch.mean((pred - noise) ** 2)
        losses.append(float(loss.detach().cpu()))
    model.train()
    return float(np.mean(losses)) if losses else float("nan")
