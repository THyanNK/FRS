from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor, nn
from tqdm import trange

from frs_core import euler_denoise, euler_reverse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the idealized Flow Reversal Steering experiment on a Gaussian mixture."
    )
    parser.add_argument("--out-dir", default="outputs/idealized", help="Directory for plots and metrics.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dim", type=int, default=7)
    parser.add_argument("--num-data", type=int, default=10_000)
    parser.add_argument("--train-steps", type=int, default=3_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mode-std", type=float, default=0.5)
    parser.add_argument("--coarse-std", type=float, default=0.2)
    parser.add_argument("--num-coarse", type=int, default=1_000)
    parser.add_argument("--frs-steps", type=str, default="2,3,5,10,20,50,100")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


class FlowMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x: Tensor, t: Tensor, obs: Optional[Tensor] = None) -> Tensor:
        if t.ndim == 1:
            t = t[:, None]
        return self.net(torch.cat([x, t], dim=-1))


def fixed_centers(dim: int, device: torch.device) -> Tensor:
    if dim < 4:
        raise ValueError("dim must be at least 4")
    centers = torch.zeros(4, dim, device=device)
    centers[:, :4] = torch.tensor(
        [
            [2.0, 2.0, 2.0, 2.0],
            [-2.0, -2.0, 2.0, 2.0],
            [2.0, -2.0, -2.0, 2.0],
            [-2.0, 2.0, -2.0, 2.0],
        ],
        device=device,
    )
    return centers


def sample_mixture(
    centers: Tensor,
    std: float,
    num: int,
    *,
    generator: torch.Generator,
) -> Tensor:
    mode_ids = torch.randint(
        centers.shape[0],
        (num,),
        generator=generator,
        device=centers.device,
    )
    eps = torch.randn(
        (num, centers.shape[1]),
        generator=generator,
        device=centers.device,
    )
    return centers[mode_ids] + std * eps


def log_prob_mixture(x: Tensor, centers: Tensor, std: float) -> Tensor:
    d = x.shape[-1]
    diff = x[:, None, :] - centers[None, :, :]
    log_comp = -0.5 * torch.sum((diff / std) ** 2, dim=-1)
    log_comp = log_comp - d * torch.log(torch.tensor(std, device=x.device))
    log_comp = log_comp - 0.5 * d * np.log(2.0 * np.pi)
    return torch.logsumexp(log_comp - np.log(centers.shape[0]), dim=1)


def train_flow(
    model: FlowMLP,
    data: Tensor,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    generator: torch.Generator,
) -> list[float]:
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    losses: list[float] = []
    n = data.shape[0]
    for step in trange(steps, desc="training flow", leave=False):
        idx = torch.randint(n, (batch_size,), generator=generator, device=data.device)
        a1 = data[idx]
        a0 = torch.randn(a1.shape, generator=generator, device=data.device)
        t = torch.rand((batch_size, 1), generator=generator, device=data.device)
        at = t * a1 + (1.0 - t) * a0
        target = a1 - a0
        pred = model(at, t.squeeze(-1), None)
        loss = torch.mean((pred - target) ** 2)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == steps:
            losses.append(float(loss.detach().cpu()))
    return losses


def evaluate_frs(
    model: FlowMLP,
    coarse: Tensor,
    centers: Tensor,
    *,
    mode_std: float,
    frs_steps: list[int],
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    base_logp = log_prob_mixture(coarse, centers, mode_std)
    for k in frs_steps:
        noise = euler_reverse(model, coarse, None, num_steps=k)
        recon = euler_denoise(model, noise, None, num_steps=k)
        recon_logp = log_prob_mixture(recon, centers, mode_std)
        rows.append(
            {
                "steps": float(k),
                "mean_distance": float(torch.linalg.norm(recon - coarse, dim=-1).mean().cpu()),
                "mean_log_density_ratio": float((recon_logp - base_logp).mean().cpu()),
                "mean_reference_log_density": float(base_logp.mean().cpu()),
                "mean_reconstruction_log_density": float(recon_logp.mean().cpu()),
                "mean_noise_l2": float(torch.linalg.norm(noise, dim=-1).mean().cpu()),
            }
        )
    return rows


def save_metrics(rows: list[dict[str, float]], out_dir: Path) -> None:
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


def plot_metrics(rows: list[dict[str, float]], out_dir: Path) -> None:
    steps = [r["steps"] for r in rows]
    distances = [r["mean_distance"] for r in rows]
    ratios = [r["mean_log_density_ratio"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(steps, distances, marker="o")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("FRS integration steps")
    axes[0].set_ylabel("Mean action displacement")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(steps, ratios, marker="o")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("FRS integration steps")
    axes[1].set_ylabel("Mean log-density ratio")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "idealized_frs_metrics.png", dpi=200)
    plt.close(fig)


def plot_projection(
    model: FlowMLP,
    coarse: Tensor,
    centers: Tensor,
    *,
    mode_std: float,
    out_dir: Path,
) -> None:
    selected_steps = [2, 10]
    with torch.no_grad():
        all_points = [coarse, centers]
        recons = {}
        for k in selected_steps:
            noise = euler_reverse(model, coarse, None, num_steps=k)
            recon = euler_denoise(model, noise, None, num_steps=k)
            recons[k] = recon
            all_points.append(recon)
        stacked = torch.cat(all_points, dim=0)
        mean = stacked.mean(dim=0, keepdim=True)
        centered = stacked - mean
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        basis = vh[:2].T

        def proj(x: Tensor) -> Tensor:
            return (x - mean) @ basis

        fig, ax = plt.subplots(figsize=(6, 5))
        c2 = proj(centers).cpu()
        ax.scatter(c2[:, 0], c2[:, 1], c="black", marker="x", s=90, label="Mixture modes")
        c0 = proj(coarse).cpu()
        ax.scatter(c0[:, 0], c0[:, 1], s=8, alpha=0.25, label="Coarse refs")
        colors = {2: "tab:orange", 10: "tab:green"}
        for k, recon in recons.items():
            p = proj(recon).cpu()
            avg_logp = log_prob_mixture(recon, centers, mode_std).mean().item()
            ax.scatter(p[:, 0], p[:, 1], s=8, alpha=0.35, c=colors[k], label=f"FRS K={k}, logp={avg_logp:.1f}")
        ax.set_title("PCA projection of idealized FRS")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "idealized_frs_projection.png", dpi=200)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    centers = fixed_centers(args.dim, device)
    data = sample_mixture(centers, args.mode_std, args.num_data, generator=generator)
    model = FlowMLP(args.dim, args.hidden_dim).to(device)
    train_losses = train_flow(
        model,
        data,
        steps=args.train_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        generator=generator,
    )

    coarse = args.coarse_std * torch.randn(
        (args.num_coarse, args.dim),
        generator=generator,
        device=device,
    )
    frs_steps = [int(x.strip()) for x in args.frs_steps.split(",") if x.strip()]
    rows = evaluate_frs(
        model,
        coarse,
        centers,
        mode_std=args.mode_std,
        frs_steps=frs_steps,
    )
    save_metrics(rows, out_dir)
    plot_metrics(rows, out_dir)
    plot_projection(model, coarse, centers, mode_std=args.mode_std, out_dir=out_dir)
    torch.save({"model_state": model.state_dict(), "args": vars(args), "train_losses": train_losses}, out_dir / "flow_model.pt")
    with (out_dir / "train_losses.json").open("w", encoding="utf-8") as f:
        json.dump(train_losses, f, indent=2)

    print(f"Saved idealized FRS outputs to {out_dir}")
    for row in rows:
        print(
            f"K={int(row['steps']):3d} "
            f"distance={row['mean_distance']:.3f} "
            f"log_density_ratio={row['mean_log_density_ratio']:.3f} "
            f"noise_l2={row['mean_noise_l2']:.3f}"
        )


if __name__ == "__main__":
    main()
