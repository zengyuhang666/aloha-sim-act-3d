# 3D Bimanual Manipulation with ACT (`ALOHA-sim` / MuJoCo)

End-to-end training and closed-loop MuJoCo evaluation of **Action Chunking with Transformers (ACT)** on the 14-DoF bimanual `AlohaTransferCube-v0` task using Hugging Face LeRobot.

## Architecture & Training Setup
- **Policy**: `ACT` (`ResNet-18` ImageNet backbone, `4L` Transformer Encoder / `1L` Decoder, `d_model=512`, `n_heads=8`, `dim_feedforward=3200`, `CVAE latent_dim=32`, `kl_weight=10.0`, `chunk_size=100`)
- **Dataset**: `lerobot/aloha_sim_transfer_cube_human` (480×640 RGB + 14-DoF joint states)
- **Training**: `5,000 steps`, `batch_size=8`, AMP enabled, Tesla T4 — **`26m 11s` (`3.18 step/s`)**
- **Environment Note**: Resolved a Python 3.13 `labmaze` Bazel wheel-build failure by installing `dm_control` and `gym-aloha` with `--no-deps`, using headless GPU rendering (`MUJOCO_GL=egl`).

## Closed-Loop Evaluation (`n=5` episodes)

| Metric | Value |
| :--- | :---: |
| Success Rate (`pc_success`) | **20.0% (1/5)** |
| Avg Max Reward (stages: 1=touch, 2=lift, 3=attempt transfer, 4=transfer) | **1.6 / 4.0** |
| Total Eval Time | `810.3 s` |

| Success Rollout (5k steps) | Failure Rollout (5k steps) |
| :---: | :---: |
| ![ALOHA Success](aloha_act5k_success_ep2.gif) | ![ALOHA Failure](aloha_act5k_fail_ep0.gif) |

## Next Steps
- Training longer (`50k–100k` steps) and evaluating `temporal_ensemble_coeff` to improve handover smoothness and success rate.
