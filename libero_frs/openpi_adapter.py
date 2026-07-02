from __future__ import annotations

from pathlib import Path
from typing import Any

from torch import Tensor


class OpenPiFlowPolicyAdapter:
    """Thin integration boundary for a local OpenPi flow policy.

    The FRS algorithm needs access to the velocity field
    ``v_theta(a_t, t | obs)``. OpenPi's public API can differ across checkouts,
    so this class deliberately keeps the boundary explicit. Replace the
    ``load`` and ``velocity`` methods with calls into your local OpenPi package.
    """

    def __init__(self, checkpoint_path: str | Path):
        self.checkpoint_path_raw = str(checkpoint_path)
        self.checkpoint_path = Path(checkpoint_path)
        self.policy: Any = None

    def load(self) -> None:
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"pi0 checkpoint path does not exist on this machine: {self.checkpoint_path_raw}"
            )
        raise NotImplementedError(
            "Connect this adapter to your local OpenPi checkout. "
            "It must expose velocity(a_t, t, obs) for true flow reversal."
        )

    def encode_obs(self, libero_obs: dict[str, Any], task_language: str) -> Any:
        raise NotImplementedError("Map LIBERO observation dict into OpenPi observation format here.")

    def velocity(self, a_t: Tensor, t: Tensor, obs: Any) -> Tensor:
        raise NotImplementedError("Call the OpenPi flow velocity field here.")

    def env_action_from_chunk(self, action_chunk: Tensor) -> list[float]:
        """Convert a generated chunk to a single LIBERO 7D env action."""

        first = action_chunk[0, 0, :7].detach().cpu().tolist()
        return [float(x) for x in first]
