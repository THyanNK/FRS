from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch
from torch import Tensor


VelocityFn = Callable[[Tensor, Tensor, Optional[Tensor]], Tensor]


@dataclass
class FRSOutput:
    """Output of one Flow Reversal Steering pass."""

    noise: Tensor
    action: Tensor


def _batch_time_like(x: Tensor, t: float) -> Tensor:
    """Return a batch-shaped time tensor for velocity networks."""

    if x.ndim == 1:
        batch = 1
    else:
        batch = x.shape[0]
    return torch.full((batch,), float(t), dtype=x.dtype, device=x.device)


@torch.no_grad()
def euler_denoise(
    velocity_fn: VelocityFn,
    noise: Tensor,
    obs: Optional[Tensor] = None,
    *,
    num_steps: int = 10,
) -> Tensor:
    """Integrate a flow policy from noise ``a_0`` to action ``a_1``.

    The velocity function should implement ``v_theta(a_t, t | obs)`` and return a
    tensor with the same shape as ``a_t``.
    """

    if num_steps <= 0:
        raise ValueError("num_steps must be positive")

    x = noise.clone()
    h = 1.0 / num_steps
    for step in range(num_steps):
        t = step * h
        x = x + velocity_fn(x, _batch_time_like(x, t), obs) * h
    return x


@torch.no_grad()
def euler_reverse(
    velocity_fn: VelocityFn,
    action: Tensor,
    obs: Optional[Tensor] = None,
    *,
    num_steps: int = 10,
) -> Tensor:
    """Integrate a flow policy backwards from reference action ``a_1`` to noise."""

    if num_steps <= 0:
        raise ValueError("num_steps must be positive")

    x = action.clone()
    h = 1.0 / num_steps
    for step in range(num_steps):
        t = 1.0 - step * h
        x = x - velocity_fn(x, _batch_time_like(x, t), obs) * h
    return x


def repeat_chunk_average(noise: Tensor, chunk_dim: int = 1) -> Tensor:
    """Average noise over the action-chunk axis and repeat it back."""

    if noise.ndim < 3:
        raise ValueError("chunk averaging expects shape [batch, chunk, dim, ...]")
    mean = noise.mean(dim=chunk_dim, keepdim=True)
    return mean.expand_as(noise).clone()


def replace_padding_noise(
    noise: Tensor,
    padding_mask: Tensor,
    *,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Replace padding dimensions with fresh unit Gaussian noise.

    ``padding_mask`` should be broadcastable to ``noise`` and True where an entry
    belongs to padding.
    """

    if padding_mask.dtype != torch.bool:
        raise TypeError("padding_mask must be a boolean tensor")
    out = noise.clone()
    fresh = torch.randn(
        out.shape,
        dtype=out.dtype,
        device=out.device,
        generator=generator,
    )
    out = torch.where(padding_mask.to(out.device), fresh, out)
    return out


@torch.no_grad()
def flow_reversal_steer(
    velocity_fn: VelocityFn,
    reference_action: Tensor,
    obs: Optional[Tensor] = None,
    *,
    num_steps: int = 10,
    average_chunk_noise: bool = False,
    padding_mask: Optional[Tensor] = None,
    replace_padding: bool = True,
    generator: Optional[torch.Generator] = None,
) -> FRSOutput:
    """Run Flow Reversal Steering for one batch of reference actions."""

    noise = euler_reverse(
        velocity_fn,
        reference_action,
        obs,
        num_steps=num_steps,
    )
    if average_chunk_noise:
        noise = repeat_chunk_average(noise)
    if padding_mask is not None and replace_padding:
        noise = replace_padding_noise(noise, padding_mask, generator=generator)
    action = euler_denoise(velocity_fn, noise, obs, num_steps=num_steps)
    return FRSOutput(noise=noise, action=action)


def make_directional_reference(
    directions: Tensor,
    *,
    chunk_horizon: int,
    action_dim: int,
    scale: float = 1.0,
    cartesian_indices: Sequence[int] = (0, 1, 2),
    gripper_index: Optional[int] = None,
    gripper_value: float = 0.0,
    padding_value: float = 0.0,
) -> Tensor:
    """Create repeated coarse directional action chunks.

    ``directions`` is shaped ``[batch, 3]`` with values such as -1, 0, or 1.
    The output shape is ``[batch, chunk_horizon, action_dim]``.
    """

    if directions.ndim != 2 or directions.shape[-1] != 3:
        raise ValueError("directions must have shape [batch, 3]")
    if len(cartesian_indices) != 3:
        raise ValueError("cartesian_indices must contain exactly three entries")

    batch = directions.shape[0]
    ref = torch.full(
        (batch, chunk_horizon, action_dim),
        float(padding_value),
        dtype=directions.dtype,
        device=directions.device,
    )
    for src_idx, action_idx in enumerate(cartesian_indices):
        ref[:, :, action_idx] = directions[:, src_idx].unsqueeze(1) * scale
    if gripper_index is not None:
        ref[:, :, gripper_index] = float(gripper_value)
    return ref


def make_padding_mask(
    action_dim: int,
    valid_dims: int,
    *,
    batch: int,
    chunk_horizon: int,
    device: Optional[torch.device] = None,
) -> Tensor:
    """Construct a [batch, chunk, dim] mask for padded action dimensions."""

    if valid_dims > action_dim:
        raise ValueError("valid_dims cannot exceed action_dim")
    mask = torch.zeros((batch, chunk_horizon, action_dim), dtype=torch.bool, device=device)
    if valid_dims < action_dim:
        mask[:, :, valid_dims:] = True
    return mask
