# Realistic Robot and Hand Plants (`v0.8`)

DexEngine models realistic arm impedance control and per-hand finger drive dynamics in Stage 3 RL through two plant
switches, `arm_plant` and `finger_plant`, enabled automatically on training launches for RB-Y1 (`rby1` × 4 hands),
AGIBOT Genie G2 CRS-B (`g2_crsb` × `sharpa_wave` & `wuji2`), and built-in floating hands (`DEXENGINE_ARM=floating`).

## Overview

| Component | Switch & default | Config file(s) | Source |
|---|---|---|---|
| RB-Y1 arm impedance plant | `arm_plant=real_impedance` (auto-default on `rby1`; `--set arm_plant=ideal` disables) | `configs/rl/arm_plant_rby1.yaml` | Output-shaft motor profiles (`armature`, Coulomb & viscous friction) from Rainbow Robotics [`rby1-sim-isaac`](https://github.com/RainbowRobotics/rby1-sim-isaac) (`src/motor_profiles.py`, Apache-2.0) + 30 Hz impedance command path |
| AGIBOT G2 CRS-B arm plant | `arm_plant=real_impedance` (auto-default on `g2_crsb`; `--set arm_plant=ideal` disables) | `configs/rl/arm_plant_g2_crsb.yaml` | Official AgiBot passive drive sysid from [`AgibotTech/genie_sim_robot_model`](https://github.com/AgibotTech/genie_sim_robot_model) (`g2_crsB_drive_params.sysid.yaml`, Apache-2.0) + ROKAE 7-link URDF caps + 30 Hz impedance controller |
| Sharpa Wave finger drive | `finger_plant=identified` (auto-default; `--set finger_plant=nominal` disables) | `configs/rl/finger_plant_sharpa_wave.yaml` | Official 22-joint MIT-mode `kp`, `kd`, `armature`, and `friction_nm` from [`sharpa-robotics/sharpa-urdf-usd-xml`](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) (`MITmode.usda`, Apache-2.0) |
| Wuji2 / XHand Pro / DG-5F-S finger drives | `finger_plant=identified` (auto-default; opt-in `--set plant_profile=vendor` for Wuji2) | `configs/rl/finger_plant_{wuji2,xhand_pro,dg5f_s}.yaml`, `configs/rl/vendor_plants/finger_plant_wuji2.yaml` | Realistic `dt = 0.01 s`-stable damping (`Kd/Kp = 0.035 s`), armature (`0.0005`), and Coulomb friction; opt-in Wuji official [`wuji-isaaclab`](https://github.com/wuji-technology/wuji-isaaclab) `HAND2_DRIVE` (Apache-2.0) |
| Arm-plant observation | `arm_plant_obs=1` (auto-default when `arm_plant=real_impedance`; `--set arm_plant_obs=0` disables) | — | Appends 35-dim per-arm token `[q - q_ref, qd, q_path - q, qd_path, q_cmd - q]` exposing joint lag and command-path state |
| Contact friction | `HAND_FRICTION=1.0`, `OBJECT_FRICTION=1.0`, `FRICTION_DECAY=0` | `configs/rl/recipe.yaml` | Flat realistic `μ = 1.0` from step 0 with per-reset `train_narrow` object DR (`0.75–1.25×`) |

## RB-Y1 arm impedance plant (`configs/rl/arm_plant_rby1.yaml`)

When `arm_plant=real_impedance` is active (`dexengine/rl/tasks/mdp/actions/arm_plant.py` and `arm_plant_kernels.py`),
both arms run under a fused float32 NVIDIA Warp CUDA implementation (with an exact PyTorch CPU/CUDA fallback via
`DEXENGINE_ARM_PLANT_BACKEND=torch`):

- **Output-shaft motor profiles (`RainbowRobotics/rby1-sim-isaac`, Apache-2.0):**
  - Shoulder (`arm_0..2`): `armature = 1.00397`, `coulomb = 3.33369 N·m`, `viscous = 6.92762 N·m·s/rad`
  - Elbow (`arm_3`): `armature = 0.242567`, `coulomb = 2.18040 N·m`, `viscous = 4.65157 N·m·s/rad`
  - Wrist (`arm_4..5`): `armature = 0.118914`, `coulomb = 1.63119 N·m`, `viscous = 3.46067 N·m·s/rad`
  - Wrist roll (`arm_6`): `armature = 0.303734`, `coulomb = 4.03049 N·m`, `viscous = 3.13564 N·m·s/rad`
- **Impedance control law:** `τ = K (q_d − q) + D(q) (q̇_d − q̇) + g(q)` with stiffness `K = [80×6, 40] N·m/rad`,
  posture-dependent damping ratio `d_scale = 1.0`, torque cap `30 N·m`, and vendor URDF velocity caps
  `[3.14159×4, 6.28319×2, 2.0944] rad/s`.
- **30 Hz command path (`arm_command_path.py`):** models the 30 Hz command hold (`hold_period_s = 0.033 s`,
  `min_age_s = 0.01 s`), transport delay (`delay_s = 0.01 s`), and minimum-time acceleration-limited reference generator
  (`arrival_time_s = 0.06 s`, `acceleration_rad_s2 = 12.0 rad/s²`).
- **Multi-hand distal mass:** uses `distal_mass.mode = as_built` and `gravity_term.enabled = false` so each mounted hand
  uses its own URDF link inertia directly.
- **Open-loop active-set clamped kinematic IK (`ik_kinematic_warp.py`):** under `arm_plant=real_impedance`, arm IK runs
  a 6-iteration active-set joint-limit-clamped DLS Warp kernel seeded open-loop from `q_ref(t + lookahead)`, eliminating
  out-of-bounds joint commands and wrist-singularity inversions under impedance lag.
- **Robot link damping:** sets `link_damping = 0.0` on robot links (leaving object rigid-body damping untouched) so
  artificial PhysX drag does not mask real motor viscous damping.

## AGIBOT Genie G2 CRS-B arm plant (`configs/rl/arm_plant_g2_crsb.yaml`)

- Combines AgiBot's official per-joint left/right passive sysid (`armature`, `dof_damping`, `dof_frictionloss`) from
  `AgibotTech/genie_sim_robot_model` (`g2_crsB_drive_params.sysid.yaml`, Apache-2.0), the 7-link ROKAE CRS-B URDF
  kinematic/inertial chain and effort/velocity caps (`110/70/19 Nm`, `3.3/5.0 rad/s`), and the same 30 Hz impedance
  stiffness (`[80×6, 40] N·m/rad`) and command-path timing (`0.033 / 0.01 / 0.01 s`).

## Four-hand finger drives (`configs/rl/finger_plant_<hand>.yaml`, `configs/rl/vendor_plants/`)

When `finger_plant=identified` is active (`dexengine/rl/tasks/scene/finger_plant.py`), each hand replaces the legacy
nominal damping (`Kd/Kp = 0.25 s`, `armature = 0.01`, `friction = 0`) with realistic `dt = 0.01 s` drive parameters:

- **Sharpa Wave (`finger_plant_sharpa_wave.yaml`):** exact 22-joint official MIT-mode `kp`, `kd`, `armature`, and
  `friction_nm` from `sharpa-robotics/sharpa-urdf-usd-xml` (`MITmode.usda`, Apache-2.0, `override_kp: true`).
- **Wuji Hand 2, XHand Pro, DG-5F-S (`configs/rl/finger_plant_<hand>.yaml`):** `kd_over_kp_s = 0.035 s`,
  `armature = 0.0005`, and per-joint Coulomb friction scaled to each joint's stiffness.
- **Opt-in Wuji Hand 2 official vendor profile (`--set plant_profile=vendor`):** loads
  `configs/rl/vendor_plants/finger_plant_wuji2.yaml` (`wuji-technology/wuji-isaaclab`, Apache-2.0, `override_kp: true`).

## Switches, reproducibility, and custom hardware plants

- **Training launches (`scripts/stage3_rl.py`):** `dexengine/rl/launch/sysid_default.py` turns on
  `arm_plant=real_impedance` (arm embodiments), `finger_plant=identified`, and `arm_plant_obs=1` automatically and
  writes the resolved values into `<exp_dir>/switches.json`.
- **Judge, render, and replay:** pass `--switches-from <exp_dir>/switches.json` so evaluation and recording always run
  under the exact plant switches the checkpoint was trained with.
- **Restoring ideal/nominal plants:** pass `--set arm_plant=ideal --set finger_plant=nominal` (and optionally
  `--set HAND_FRICTION=2.0 --set OBJECT_FRICTION=2.0 --set FRICTION_DECAY=1` to match `v0.2.1` contact friction).
- **Opt-in arm-path retiming:** Stage 2 supports `--retime-arm-path plant:<tol_rad>`
  (`dexengine/placement/retime/arm_path.py`) to slow arm references that exceed the 30 Hz command-path acceleration cap;
  default is `off`.
- **Using your own hardware identification:** replace `configs/rl/arm_plant_<arm>.yaml` and/or
  `configs/rl/finger_plant_<hand>.yaml` with parameters identified on your physical robot before running Stage 3 RL
  (checkpoints are tied to the plant they were trained in).
