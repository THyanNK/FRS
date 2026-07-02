from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class LiberoTaskContext:
    suite_name: str
    task_id: int
    task_name: str
    task_language: str
    bddl_file: str
    init_states: Any


def add_libero_to_path(libero_root: str | Path) -> None:
    root = str(Path(libero_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)


def configure_libero_paths(
    *,
    libero_root: str | Path,
    dataset_dir: str | Path | None = None,
    config_dir: str | Path | None = None,
) -> Path:
    """Create a workspace-local LIBERO config before importing LIBERO."""

    root = Path(libero_root).resolve()
    benchmark_root = root / "libero" / "libero"
    dataset_path = Path(dataset_dir).resolve() if dataset_dir else root / "datasets"
    cfg_dir = Path(config_dir).resolve() if config_dir else root.parent / ".libero"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = cfg_dir / "config.yaml"
    os.environ["LIBERO_CONFIG_PATH"] = str(cfg_dir)
    cfg = {
        "benchmark_root": str(benchmark_root),
        "bddl_files": str(benchmark_root / "bddl_files"),
        "init_states": str(benchmark_root / "init_files"),
        "datasets": str(dataset_path),
        "assets": str(benchmark_root / "assets"),
    }
    cfg_file.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_file


def load_libero_init_states(path: str | Path) -> Any:
    import torch

    try:
        return torch.load(path, weights_only=False)
    except TypeError:
        return torch.load(path)


def load_task_context(
    *,
    libero_root: str | Path,
    dataset_dir: str | Path | None = None,
    suite_name: str,
    task_id: int,
) -> LiberoTaskContext:
    configure_libero_paths(libero_root=libero_root, dataset_dir=dataset_dir)
    add_libero_to_path(libero_root)
    from libero.libero import benchmark, get_libero_path

    benchmark_dict = benchmark.get_benchmark_dict()
    if suite_name not in benchmark_dict:
        raise KeyError(f"Unknown LIBERO suite {suite_name}; choices={list(benchmark_dict)}")
    suite = benchmark_dict[suite_name]()
    task = suite.get_task(task_id)
    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    init_states_file = os.path.join(
        get_libero_path("init_states"),
        task.problem_folder,
        task.init_states_file,
    )
    return LiberoTaskContext(
        suite_name=suite_name,
        task_id=task_id,
        task_name=task.name,
        task_language=task.language,
        bddl_file=bddl_file,
        init_states=load_libero_init_states(init_states_file),
    )


def make_offscreen_env(
    *,
    libero_root: str | Path,
    dataset_dir: str | Path | None = None,
    bddl_file: str,
    camera_height: int,
    camera_width: int,
):
    configure_libero_paths(libero_root=libero_root, dataset_dir=dataset_dir)
    add_libero_to_path(libero_root)
    from libero.libero.envs import OffScreenRenderEnv

    return OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=camera_height,
        camera_widths=camera_width,
    )
