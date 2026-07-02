from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from common_config import deep_get, ensure_dir, load_config, resolve_config_path
from frs_core import flow_reversal_steer
from libero_frs.libero_env import load_task_context
from libero_frs.openpi_adapter import OpenPiFlowPolicyAdapter
from libero_frs.steering import vlm_action_to_reference
from vlm_clients import build_vlm_client


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-shot LIBERO FRS runner scaffold.")
    parser.add_argument("--config", default="configs/frs_libero.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Check paths, VLM parsing, and task metadata only.")
    parser.add_argument("--check-vlm", action="store_true", help="Call the configured VLM once without an image.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    out_dir = ensure_dir(resolve_config_path(cfg, "paths.output_dir"))
    libero_root = resolve_config_path(cfg, "paths.libero_root")
    dataset_dir = resolve_config_path(cfg, "paths.libero_dataset_dir")
    ckpt_raw = str(deep_get(cfg, "paths.pi0_checkpoint_path"))
    ckpt_path = Path(ckpt_raw)
    ckpt_exists = ckpt_path.exists()
    if os.name == "nt" and ckpt_raw.startswith("/"):
        ckpt_exists = False

    print(f"LIBERO root: {libero_root}")
    print(f"LIBERO dataset dir: {dataset_dir} ({'exists' if dataset_dir.exists() else 'missing'})")
    print(f"pi0 checkpoint: {ckpt_raw} ({'exists' if ckpt_exists else 'missing on this machine'})")
    print(f"Output dir: {out_dir}")

    suite = deep_get(cfg, "libero.suite")
    task_ids = deep_get(cfg, "libero.task_ids", [])
    contexts = []
    for task_id in task_ids:
        ctx = load_task_context(
            libero_root=libero_root,
            dataset_dir=dataset_dir,
            suite_name=suite,
            task_id=int(task_id),
        )
        contexts.append(ctx)
        print(f"[task] {suite}/{task_id}: {ctx.task_language}")

    if args.check_vlm:
        vlm = build_vlm_client(cfg["vlm"])
        action = vlm.infer_action(task_language=contexts[0].task_language if contexts else "pick up the bowl")
        ref = vlm_action_to_reference(action, frs_cfg=cfg["frs"])
        print("VLM action:", action)
        print("Reference shape:", tuple(ref.reference.shape), "padding mask:", tuple(ref.padding_mask.shape))

    if args.dry_run:
        summary = {
            "libero_root": str(libero_root),
            "dataset_dir": str(dataset_dir),
            "pi0_checkpoint_path": ckpt_raw,
            "suite": suite,
            "task_ids": task_ids,
            "dry_run": True,
        }
        (out_dir / "dry_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote {out_dir / 'dry_run_summary.json'}")
        return

    adapter = OpenPiFlowPolicyAdapter(ckpt_raw)
    adapter.load()

    # Full execution loop is intentionally compact. The hard dependency is the
    # OpenPi adapter, which must expose encode_obs() and velocity().
    vlm = build_vlm_client(cfg["vlm"])
    for ctx in contexts:
        task_dir = ensure_dir(out_dir / f"{suite}_task{ctx.task_id:03d}")
        # Import only when executing, so dry-run works without robosuite.
        from libero_frs.libero_env import make_offscreen_env

        env = make_offscreen_env(
            libero_root=libero_root,
            dataset_dir=dataset_dir,
            bddl_file=ctx.bddl_file,
            camera_height=int(deep_get(cfg, "libero.camera_height")),
            camera_width=int(deep_get(cfg, "libero.camera_width")),
        )
        try:
            for ep in range(int(deep_get(cfg, "libero.episodes_per_task"))):
                env.seed(int(deep_get(cfg, "libero.seed")) + ep)
                obs = env.reset()
                ctx_init = ctx.init_states[ep % len(ctx.init_states)]
                env.set_init_state(ctx_init)
                done = False
                steps = 0
                ep_records = []
                while not done and steps < int(deep_get(cfg, "libero.max_steps")):
                    policy_obs = adapter.encode_obs(obs, ctx.task_language)
                    # TODO: pass a rendered image_path after wiring camera capture.
                    vlm_action = vlm.infer_action(task_language=ctx.task_language, image_path=None)
                    ref = vlm_action_to_reference(vlm_action, frs_cfg=cfg["frs"])
                    frs = flow_reversal_steer(
                        adapter.velocity,
                        ref.reference,
                        policy_obs,
                        num_steps=int(deep_get(cfg, "frs.num_flow_steps")),
                        average_chunk_noise=bool(deep_get(cfg, "frs.average_chunk_noise")),
                        padding_mask=ref.padding_mask,
                        replace_padding=bool(deep_get(cfg, "frs.replace_padding_noise")),
                    )
                    env_action = adapter.env_action_from_chunk(frs.action)
                    obs, reward, done, info = env.step(env_action)
                    ep_records.append(
                        {
                            "step": steps,
                            "vlm": vlm_action.raw_json,
                            "reward": float(reward),
                            "done": bool(done),
                        }
                    )
                    steps += 1
                (task_dir / f"episode_{ep:03d}.json").write_text(
                    json.dumps(ep_records, indent=2),
                    encoding="utf-8",
                )
        finally:
            env.close()


if __name__ == "__main__":
    main()
