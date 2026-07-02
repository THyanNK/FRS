from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dsbc import NpzNoiseDataset, train_dsbc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DSBC noise policy from an NPZ dataset.")
    parser.add_argument("--data", required=True, help="NPZ with obs and noise arrays.")
    parser.add_argument("--out-dir", default="outputs/dsbc", help="Output directory.")
    parser.add_argument("--steps", type=int, default=12_500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--loss", choices=["nll", "mse"], default="nll")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = NpzNoiseDataset(args.data)
    result = train_dsbc(
        dataset,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        loss_type=args.loss,
        device=args.device,
        seed=args.seed,
    )
    torch.save(
        {
            "model_state": result.model.state_dict(),
            "train_loss": result.train_loss,
            "val_loss": result.val_loss,
            "args": vars(args),
        },
        out_dir / "dsbc_policy.pt",
    )
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "train_loss": result.train_loss,
                "val_loss": result.val_loss,
                "args": vars(args),
            },
            f,
            indent=2,
        )
    print(f"Saved DSBC checkpoint to {out_dir / 'dsbc_policy.pt'}")


if __name__ == "__main__":
    main()
