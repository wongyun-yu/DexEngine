# Realistic Robot and Hand Plants (`v0.5.5`)

DexEngine models realistic arm impedance control and per-hand finger drive dynamics in Stage 3 RL through two plant
switches, `arm_plant` and `finger_plant`, both enabled automatically on training launches for all four supported
RB-Y1 hand combinations (`wuji2`, `xhand_pro`, `dg5f_s`, `sharpa_wave`), and `finger_plant` on built-in floating-hand
embodiments (`DEXENGINE_ARM=floating`).

## Overview

| Component | Switch & default | Config file(s) | Source |
|---|---|---|---|
| RB-Y1 arm impedance plant | `arm_plant=real_impedance` (auto-default on `rby1`; `--set arm_plant=ideal` disables) | `configs/rl/arm_plant_rby1.yaml` | Output-shaft motor profiles (`armature`, Coulomb & viscous friction) from Rainbow Robotics [`rby1-sim-isaac`](https://github.com/RainbowRobotics/rby1-sim-isaac) (`src/motor_profiles.py`, Apache-2.0) + RB-Y1 30 Hz impedance command path |
| 4-hand finger drives | `finger_plant=identified` (auto-default on `rby1` and `floating`; `--set finger_plant=nominal` disables) | `configs/rl/finger_plant_{wuji2,xhand_pro,dg5f_s,sharpa_wave}.yaml` | Realistic `dt = 0.01 s`-stable damping (`Kd/Kp = 0.035 s`), rotor armature (`0.0005`), and per-joint Coulomb friction scaled to each hand's actuator stiffness |
| Arm-plant observation | `arm_plant_obs=1` (auto-default when `arm_plant=real_impedance`; `--set arm_plant_obs=0` disables) | — | Appends 35-dim per-arm token `[q - q_ref, qd, q_path - q, qd_path, q_cmd - q]` exposing joint lag and command-path state |
| Contact friction | `HAND_FRICTION=1.0`, `OBJECT_FRICTION=1.0`, `FRICTION_DECAY=0` | `configs/rl/recipe.yaml` | Flat realistic `μ = 1.0` from step 0 with per-reset `train_narrow` object DR (`0.75–1.25×`) |

## RB-Y1 arm impedance plant (`configs/rl/arm_plant_rby1.yaml`)

When `arm_plant=real_impedance` is active (`dexengine/rl/tasks/mdp/actions/arm_plant.py` and `arm_plant_kernels.py`),
both arms run under a fused float32 NVIDIA Warp CUDA implementation (with an exact PyTorch CPU/CUDA fallback via
`DEXENGINE_ARM_PLANT_BACKEND=torch`) of the RB-Y1 impedance controller:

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
- **Multi-hand distal mass:** uses `distal_mass.mode = as_built` and `gravity_term.enabled = false` so each of the four
  hands (`wuji2`, `xhand_pro`, `dg5f_s`, `sharpa_wave`) uses its own URDF link inertia directly.
- **Open-loop active-set clamped kinematic IK (`ik_kinematic_warp.py`):** under `arm_plant=real_impedance`, arm IK runs
  a 6-iteration active-set joint-limit-clamped DLS Warp kernel seeded open-loop from `q_ref(t + lookahead)`, eliminating
  out-of-bounds joint commands and wrist-singularity inversions under impedance lag.
- **Robot link damping:** sets `link_damping = 0.0` on robot links (leaving object rigid-body damping untouched) so
  artificial PhysX drag does not mask real motor viscous damping.

## Four-hand finger drives (`configs/rl/finger_plant_<hand>.yaml`)

When `finger_plant=identified` is active (`dexengine/rl/tasks/scene/finger_plant.py`), each hand's finger actuator group
replaces the legacy nominal damping (`Kd/Kp = 0.25 s`, `armature = 0.01`, `friction = 0`) with realistic `dt = 0.01 s`
drive settings:

- `kd_over_kp_s = 0.035 s` (matching each hand's per-joint `finger_kp` in `configs/robots/hands/<hand>.yaml`),
- `armature = 0.0005`,
- Per-joint Coulomb friction (`friction_nm`) scaled cleanly to each joint's stiffness and actuator class.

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
