from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from frs_core import make_directional_reference, make_padding_mask
from vlm_clients import VLMAction


@dataclass
class ReferenceAction:
    reference: Tensor
    padding_mask: Tensor
    scale: float


def vlm_action_to_reference(
    action: VLMAction,
    *,
    frs_cfg: dict,
    batch: int = 1,
    device: str | torch.device = "cpu",
) -> ReferenceAction:
    """Convert a parsed VLM steering action into a padded FRS reference chunk."""

    motion_key = action.motion_scale_key()
    scale = float(frs_cfg["less_scale"] if motion_key == "less" else frs_cfg["more_scale"])
    directions = torch.tensor([action.normalized_coords()], dtype=torch.float32, device=device)
    if batch != 1:
        directions = directions.expand(batch, -1).clone()
    reference = make_directional_reference(
        directions,
        chunk_horizon=int(frs_cfg["chunk_horizon"]),
        action_dim=int(frs_cfg["action_dim"]),
        scale=scale,
        cartesian_indices=tuple(int(x) for x in frs_cfg["cartesian_indices"]),
        gripper_index=6 if int(frs_cfg["valid_action_dim"]) >= 7 else None,
        gripper_value=float(frs_cfg.get("gripper_value", 0.0)),
        padding_value=float(frs_cfg.get("padding_value", 0.0)),
    )
    padding_mask = make_padding_mask(
        int(frs_cfg["action_dim"]),
        int(frs_cfg["valid_action_dim"]),
        batch=batch,
        chunk_horizon=int(frs_cfg["chunk_horizon"]),
        device=torch.device(device),
    )
    return ReferenceAction(reference=reference, padding_mask=padding_mask, scale=scale)
