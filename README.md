# Flow Reversal Steering Reproduction Scaffold

This directory contains a practical reproduction scaffold for the Flow Reversal
Steering (FRS) paper. The original paper repository is not included in this
workspace; the project page currently marks code as coming soon. The files here
therefore focus on two goals:

1. Provide a runnable local reproduction of the paper's idealized FRS analysis.
2. Provide reusable FRS and DSBC modules that can be connected to OpenPi,
   LIBERO, DROID, or another flow-matching robot policy.

This workspace now also includes a LIBERO/pi0 scaffold:

- LIBERO source is expected at `LIBERO/`.
- LIBERO datasets default to `LIBERO/datasets`.
- The pi0 checkpoint path is configured as
  `/inspire/hdd/project/robot-reasoning/songweixi-240108120099/_cache/openai/openpi-assets/checkpoints/pi0_base`.
- VLM steering supports both an external OpenAI-compatible API and local
  Qwen3-VL through transformers.

## Reproduction Levels

### Current LIBERO/pi0 Setup

First run a local metadata dry-run. This checks the config, initializes a
workspace-local `.libero/config.yaml`, and loads LIBERO task metadata without
downloading data, calling the VLM, or loading pi0:

```powershell
cd "E:\科研\Flow_Reversal"
python -m libero_frs.run_zero_shot_frs --config configs/frs_libero.yaml --dry-run
```

Download LIBERO-100 demonstrations into the same local LIBERO folder. LIBERO
uses `libero_100` as the dataset package for `libero_90/libero_10`:

```powershell
python -m libero_frs.download_data --config configs/frs_libero.yaml --datasets libero_100 --use-huggingface
```

To download all LIBERO datasets:

```powershell
python -m libero_frs.download_data --config configs/frs_libero.yaml --datasets all --use-huggingface
```

External VLM API mode uses `vlm.provider: external_api` in
`configs/frs_libero.yaml`. Set the configured API key environment variable
before checking the VLM path:

```powershell
$env:OPENAI_API_KEY="your_key"
python -m libero_frs.run_zero_shot_frs --config configs/frs_libero.yaml --dry-run --check-vlm
```

For local Qwen3-VL, install the extra dependencies and set
`vlm.provider: local_qwen3_vl` plus `vlm.local_qwen3_vl.model_path`:

```powershell
pip install -r requirements-vlm-local.txt
python -m libero_frs.run_zero_shot_frs --config configs/frs_libero.yaml --dry-run --check-vlm
```

The full LIBERO FRS runner is:

```powershell
python -m libero_frs.run_zero_shot_frs --config configs/frs_libero.yaml
```

Before this can reproduce paper-level LIBERO success rates,
`libero_frs/openpi_adapter.py` must be connected to the local OpenPi/pi0
implementation so that it exposes `encode_obs()` and the flow velocity field
`velocity(a_t, t, obs)`.

### Level 0: Local Idealized FRS

This is the fastest sanity check and does not require robot simulators. It
matches the appendix experiment where a flow-matching model is trained on a
7D Gaussian mixture, then FRS is applied to coarse out-of-distribution actions.

Run:

```powershell
cd "E:\科研\Flow_Reversal"
python run_idealized_frs.py --train-steps 3000 --out-dir outputs/idealized
```

On some Windows Python environments, importing PyTorch and matplotlib together
can trigger a duplicate Intel OpenMP runtime error. For a smoke test or local
plot generation, run:

```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
python run_idealized_frs.py --train-steps 3000 --out-dir outputs/idealized
```

Outputs:

- `outputs/idealized/metrics.csv`
- `outputs/idealized/metrics.json`
- `outputs/idealized/idealized_frs_metrics.png`
- `outputs/idealized/idealized_frs_projection.png`
- `outputs/idealized/flow_model.pt`

Expected qualitative result:

- Fewer FRS integration steps usually move coarse actions farther.
- Fewer steps often increase the mean log-density ratio more strongly.
- More steps reconstruct closer to the reference action but are less useful as
  an in-distribution projection.

### Level 1: Core FRS Integration

Use `frs_core.py` once you have a flow policy velocity function:

```python
from frs_core import flow_reversal_steer, make_directional_reference

def velocity_fn(a_t, t, obs):
    # Wrap your OpenPi / flow policy velocity field here.
    return policy.velocity(a_t, t, obs)

reference = make_directional_reference(
    directions,          # [batch, 3], values in {-1, 0, 1}
    chunk_horizon=10,
    action_dim=32,
    scale=1.0,
    cartesian_indices=(0, 1, 2),
    gripper_index=6,
    gripper_value=0.0,
    padding_value=0.0,
)

out = flow_reversal_steer(
    velocity_fn,
    reference,
    obs,
    num_steps=10,
    average_chunk_noise=True,
    padding_mask=padding_mask,
)
action_to_execute = out.action[:, :10]
noise_for_dsbc = out.noise
```

The wrapper intentionally does not assume an OpenPi API because the public code
surface can change. The only required contract is:

```python
velocity_fn(a_t, t, obs) -> velocity with same shape as a_t
```

### Level 2: LIBERO Zero-Shot FRS and DSBC

Required external pieces:

- LIBERO benchmark source at `LIBERO/`.
- LIBERO demonstrations under `LIBERO/datasets`.
- pi0 checkpoint at
  `/inspire/hdd/project/robot-reasoning/songweixi-240108120099/_cache/openai/openpi-assets/checkpoints/pi0_base`.
- A VLM endpoint for VLM steering, either `external_api` or `local_qwen3_vl`.
- A wrapper that converts LIBERO observations into the OpenPi policy input and
  exposes the pi0 flow velocity field.

Suggested milestones:

1. Base policy evaluation:
   - Run 50 episodes per task.
   - Use chunk execution horizon 10.
   - Evaluate LIBERO-Goal/Object/Spatial and the LIBERO-90 hard subset.

2. Directional reference action generation:
   - VLM emits `[x, y, z]` in `{-1, 0, 1}` plus `motion_amount`.
   - Convert to normalized delta end-effector action.
   - Set rotation and gripper defaults as in the appendix.
   - Pad to the VLA action dimension.

3. FRS zero-shot:
   - Reverse reference action with 10 Euler steps.
   - Optionally average/repeat non-padding noise over the chunk axis.
   - Replace padding noises with unit Gaussian.
   - Denoise and execute the first 10 actions.

4. DSBC:
   - Save successful zero-shot FRS rollouts as `(obs, noise)` pairs.
   - Use `train_dsbc.py` as a vector-observation baseline or adapt `dsbc.py`
     to image observations with the DSRL-style CNN encoder.
   - Paper hyperparameters:
     - hidden dims `(128, 128, 128)`
     - 12,500 train steps
     - batch size 128
     - learning rate `1e-4`
     - NLL loss

Example vector DSBC command after exporting `obs` and `noise` arrays:

```powershell
python train_dsbc.py --data outputs/libero_task13/noise_dataset.npz --out-dir outputs/libero_task13/dsbc
```

### Level 3: DSRL + FRS

Required external pieces:

- A SAC implementation over latent noise actions.
- Replay buffer support for prefilled FRS trajectories.
- Environment reward and success detection.

Minimal algorithmic changes relative to DSRL:

1. Pre-fill replay buffer with FRS trajectories.
2. Add a BC auxiliary term over successful FRS trajectories:

```text
actor_loss = dsrl_actor_loss + beta * bc_loss
```

Paper settings:

- Multiple-success setting: 20 FRS rollouts per task, successes and failures.
- One-success setting: run FRS until one success, then warm-start DSRL.
- BC auxiliary coefficient: `1.0`.
- SAC critic ensemble size: `10`.
- Discount: `0.999`.

### Level 4: Real-World DROID

Required external pieces:

- DROID Franka setup.
- Open-source `pi05_droid_jointpos` checkpoint.
- Robot safety stack, calibration, and logging.

Human FRS interface:

- Keys `W/A/S/D/Q/E` for Cartesian translation.
- One key to change gripper state.
- One key to defer to the base policy.
- Convert keypresses through IK to joint-position chunks.
- Reverse through the flow policy and execute first 10 actions.

DSBC real-world data:

- 10 successful human-FRS trajectories per task.
- Train a small noise policy.
- Paper reports about 1 GB GPU memory and under one minute per task.

## File Map

- `configs/frs_libero.yaml`: LIBERO, pi0, FRS, and VLM configuration.
- `frs_core.py`: Euler denoising, flow reversal, directional references,
  chunk-noise averaging, padding-noise replacement.
- `vlm_clients.py`: external API and local Qwen3-VL steering clients.
- `libero_frs/download_data.py`: config-driven LIBERO dataset downloader.
- `libero_frs/run_zero_shot_frs.py`: LIBERO zero-shot FRS runner scaffold.
- `libero_frs/openpi_adapter.py`: explicit OpenPi/pi0 integration boundary.
- `libero_frs/steering.py`: converts VLM JSON actions into FRS references.
- `dsbc.py`: vector-observation DSBC dataset, Gaussian noise policy, and
  training loop.
- `train_dsbc.py`: CLI for DSBC training on exported `.npz` datasets.
- `run_idealized_frs.py`: runnable idealized FRS experiment.
- `requirements.txt`: lightweight local dependencies.
- `requirements-vlm-local.txt`: additional dependencies for local Qwen3-VL.

## Notes

- The paper's math and pseudocode assume a velocity field. If your policy only
  exposes a denoising sampler, you need to expose or approximate the per-step
  velocity before this implementation can perform true flow reversal.
- The generated code avoids hard-coding LIBERO/OpenPi APIs because the official
  FRS implementation is not public in this workspace. Keep `velocity_fn` as the
  integration boundary.
- The current LIBERO dry-run is expected to warn when `LIBERO/datasets` is
  missing; download the dataset before full environment evaluation.
- For full paper reproduction, prioritize LIBERO before DROID. It isolates FRS
  correctness from robot hardware, calibration, and safety issues.
