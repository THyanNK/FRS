from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from common_config import deep_get, load_config, resolve_config_path
from libero_frs.libero_env import configure_libero_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download LIBERO datasets into the configured local LIBERO folder.")
    parser.add_argument("--config", default="configs/frs_libero.yaml")
    parser.add_argument(
        "--datasets",
        default=None,
        choices=["all", "libero_goal", "libero_spatial", "libero_object", "libero_100"],
        help="Defaults to all. LIBERO's script uses libero_100 for libero_90/libero_10 demonstrations.",
    )
    parser.add_argument("--use-huggingface", action="store_true", help="Use Hugging Face download source.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    libero_root = resolve_config_path(cfg, "paths.libero_root")
    dataset_dir = resolve_config_path(cfg, "paths.libero_dataset_dir")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    script = libero_root / "benchmark_scripts" / "download_libero_datasets.py"
    if not script.exists():
        raise FileNotFoundError(f"LIBERO download script not found: {script}")
    config_file = configure_libero_paths(libero_root=libero_root, dataset_dir=dataset_dir)

    datasets = args.datasets or "all"
    cmd = [
        sys.executable,
        str(script),
        "--download-dir",
        str(dataset_dir),
        "--datasets",
        datasets,
    ]
    if args.use_huggingface or deep_get(cfg, "libero.download_source", "huggingface") == "huggingface":
        cmd.append("--use-huggingface")
    print("Running:", " ".join(cmd))
    env = os.environ.copy()
    env["LIBERO_CONFIG_PATH"] = str(config_file.parent)
    subprocess.run(cmd, cwd=str(libero_root), env=env, check=True)


if __name__ == "__main__":
    main()
