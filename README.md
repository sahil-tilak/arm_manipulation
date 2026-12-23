# arm_manipulation

Forward kinematics (FK), Jacobian and inverse kinematics (IK) for robot arms, written from scratch in Python/numpy and checked against MuJoCo.
First arm: the 5-joint **SO-101** from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

Status: work in progress. Done: FK, Jacobian, IK, and a MuJoCo control loop that drives the SO-101 with this IK. The control-loop test **failed its pre-registered rule: 23/25 reached, 24 needed** (see [MuJoCo control loop](#mujoco-control-loop-week-4)). Open: the planned fix for that. Later: a Gazebo arm and classical pick-and-place.

Design choices, with reasons and costs, are in [`DECISIONS.md`](DECISIONS.md).

## Results

All 110 tests pass (`pytest`, about 30 s). The IK and kinematics results are below; the control-loop result has its own section.

| Part | Checked against | Result |
|---|---|---|
| FK | Hand-worked 2-link arm (3 poses); MuJoCo's own gripper position at 10 random SO-101 poses | Matches to 1e-6 m |
| Jacobian | Hand-worked 2-link values; finite differences of my FK; MuJoCo's own Jacobian (`mj_jacSite`), at random SO-101 poses | Matches to 1e-8 (finite differences) and 1e-9 (MuJoCo) |
| IK | 100 reachable SO-101 targets (made with my FK from random joint angles), each solve from a random start pose | **100/100 within 1 mm** (bar: 95%) |
| IK | 6 unreachable targets (1.5 × the arm's maximum reach) | All report failure cleanly: no NaN, joints inside limits, closest attempt returned |

### Why the IK uses restarts

- With a single random start, a reference solver reached only **73/100**.
- Diagnosis: 26 of the 27 failures ended with a joint pressed against its limit. Each step pushed the joint further into its stop, clamping undid the push, and the solve stalled.
- Ruled out: damping (0.001 / 0.01 / 0.05 gave 70 / 73 / 74). Starting near the answer solved 100/100, so the solver itself was fine.
- Fix: retry from a new random pose when an attempt fails (1 restart → 90/100, 2 → 97, 5 → 99 in the diagnosis).
- My IK with one attempt reproduced the 73/100 exactly; with up to 5 restarts it solves 100/100.

The pass rules were written before any run. They and the calibration are in [`NOTES.md`](NOTES.md).

## MuJoCo control loop (Week 4)

My IK drives the simulated SO-101. The arm is told to move its gripper point in a straight line from home to a goal, and the test asks whether it gets there and stays there.

**Result: FAIL. 23 of 25 goals reached; the rule needed 24.** Both misses are goals just above the base. The cause is not proven (two hypotheses below).

### The loop

Every tick (50 Hz, 0.02 s):

- A target point moves 1 mm along a straight line from the home gripper point to the goal (0.05 m/s).
- My IK solves for joint angles that put the gripper point on the target point. It starts from the last command and uses no restarts (a restart begins from a random pose, so the arm would jump).
- If IK misses its 1 mm tolerance, its best angles are sent anyway and the miss is counted.
- The angles go to MuJoCo's position actuators: I send angles, MuJoCo's servo makes the torque.
- Home is the zero pose (all joints 0). The model has no keyframe.
- The gripper point is measured with MuJoCo's site `gripperframe`, not with my FK.

### The pass rule

Written in [`NOTES.md`](NOTES.md) and committed (`3c7dc3e`) before the calibration (`f9f5026`) and the test run (`15d53c4`).

- Reached: tip error under tol, every joint speed under 0.05 rad/s, both held for 0.2 s, within 3 s after the ramp ends.
- tol comes from 3 calibration goals (seed 2002): tol = 2 × the worst settled error, rounded up to a whole mm.
- Test: 25 goals (seed 1001). Pass needs at least 24 reached. No re-runs, no extra goals after the results.

Calibration: settled errors 0.070 / 0.772 / 0.401 mm, so the worst is 0.772 mm and **tol = 2 mm**. (The calibration CSV says `reached = no` for all three because tol was 0 there on purpose.)

### Results (seed 1001, tol 2 mm)

| | Result |
|---|---|
| Goals reached | **23 / 25: FAIL** (24 needed) |
| Final error, reached goals | 0.151 to 0.995 mm |
| Settle time, reached goals | 0.18 s for 18 of 23; slowest 0.42 s (trial 21) |
| IK misses, reached goals | 0 |

The two failures:

| Trial | Goal x, y, z (m) | Final error | IK misses | Joint at limit |
|---|---|---|---|---|
| 6 | 0.0061, −0.0105, 0.4536 | 16.124 mm | 168 | `shoulder_pan` |
| 9 | 0.0068, −0.0452, 0.4593 | 2.518 mm | 153 | `shoulder_pan` |

Trial 9 ended 0.5 mm above tol, but its IK still missed on 153 ticks. Trial 21 was reached, but it also ended with `shoulder_pan` at its limit and had the slowest settle. "At its limit" means within 0.01 rad. Full rows are in `results/mujoco_test_run.csv`.

### Why it failed: two hypotheses, neither proven

No joint-angle trace was logged, so neither hypothesis has been tested. What is known: the two failures and trial 21 are near the vertical line through the pan axis, above the base, at about z = 0.45 m. Trials 3 and 24 are in the same region and were reached with no joint at a limit.

| Trial | Result | Distance from pan axis | Angle from home direction | Height z | Pan at limit |
|---|---|---|---|---|---|
| 3 | reached | 17 mm | 124° | 0.443 m | no |
| 24 | reached | 26 mm | 116° | 0.361 m | no |
| 21 | reached (slowest) | 29 mm | 135° | 0.440 m | yes |
| 6 | **failed** | 34 mm | 162° | 0.454 m | yes |
| 9 | **failed** | 55 mm | 125° | 0.459 m | yes |

The pan axis is the vertical line at x = 0.039 m, y = 0 in the base frame. The distance and angle columns are computed from the goal coordinates and the model after the run. They were not logged during it. The pan range is ±110° (±1.92 rad).

**Hypothesis 1: the pan has almost no leverage near its axis.** Turning the pan barely moves the gripper point there, so the pan column of the Jacobian (axis × (tip − joint)) is tiny. IK then asks for large pan moves, the pan hits its limit, and with no restarts the loop stays stuck. Trials 3 and 24 weaken this: they are just as close to the axis (17 mm and 26 mm) and were reached cleanly.

**Hypothesis 2: the goals are behind the pan axis, beyond the pan range.** All five goals lie 116° to 162° away from the home direction, past the ±110° pan range. To reach one, the arm must lean back over the top. The local IK sometimes finds that lean-back shape (trials 3 and 24) and sometimes drives the pan into its limit (trials 6, 9, 21). This fits all five cases better than Hypothesis 1. It does not say which goals will fail, and it is also unproven.

### A flaw in the test design, found after the run

The "in front of the robot" filter (`make_targets` in `experiment.py`) keeps a goal if its (x, y) points the same way as the home tip, measured **from the world origin**. The pan axis is 39 mm in front of the origin. All five goals above have x between 0.006 and 0.030 m, so they pass the filter but sit behind the pan axis. The result stays FAIL: no re-run, and no goals dropped.

### Limitations

- One test run, 25 goals, one seed. That is a small sample.
- Causes unproven: no joint trace was logged.
- A goal can be reachable while the straight line to it is not. The loop has no fallback for that.
- Position only (no gripper orientation), and no collision checking.

### Next step (not done)

- Solve the goal once with restarts before moving. Then fall back to a joint-space ramp if the straight line stalls.
- Rejected: removing near-axis goals and re-running. That would drop the hard cases after seeing results.

### Run it

```bash
python scripts/mujoco_demo.py                  # one goal in the viewer (--goal X Y Z, --tol-mm N)
python scripts/mujoco_calibrate.py             # 3 calibration goals -> results/mujoco_calibration.csv
python scripts/mujoco_test_run.py --tol-mm 2   # 25 test goals       -> results/mujoco_test_run.csv
```

The last two write to `results/` and refuse to overwrite an existing file.

## How it works

- **Chain** (`chain.py`): an arm is a list of revolute joints, URDF-style. Each joint has a fixed offset from the previous joint (4×4 transform at angle 0) and a rotation axis. A fixed `tool` offset gives the gripper point. Nothing is specific to the SO-101.
- **FK** (`fk.py`): walk the chain from the base: for each joint, apply its offset, then its rotation (Rodrigues' formula, any axis), then the tool offset.
- **Jacobian** (`jacobian.py`): position Jacobian, 3 × n. Column i = joint axis × (tool point − joint position), with the axis turned into the base frame.
- **IK** (`ik.py`): iterative damped least squares, position only:
  - each step: `dq = Jᵀ (J Jᵀ + λ² I)⁻¹ e`, with damping λ = 0.01 m
  - step length capped at 0.2 rad, joints clamped to their limits after every step
  - success when the gripper point is within 1 mm; at most 200 steps per attempt
  - up to 5 restarts from random poses; if all fail, the attempt with the lowest error is returned
- **MuJoCo bridge** (`mujoco_chain.py`): reads the SO-101 model and builds a `Chain` from it. The gripper point is the site `gripperframe` (5 arm joints; the jaw joint does not move it).

The kinematics code uses only numpy, so a ROS 2 node can import it later.

## Limitations

- Position only: IK does not control the gripper's orientation.
- No collision checking.
- IK is local: restarts make failures rare, not impossible.

## Who wrote what

I wrote the FK, Jacobian and IK code, and the four control-loop pieces (`next_waypoint`, `control_tick`, `check_arrival`, `run_trial`), guided by comments and failing unit tests prepared with Claude Code (an AI coding assistant). Claude Code wrote the setup scripts, the MuJoCo-to-chain builder, the MuJoCo sim wrapper, the goal generator, the control-loop scripts, the fake sim used in the tests, and the tests.

The 23/25 dev check in [`DECISIONS.md`](DECISIONS.md) was a throwaway loop written by Claude Code. Its code and output were not kept.

## Set up from a fresh clone

Tested on WSL2, Ubuntu 24.04, Python 3.12, MuJoCo 4.1.0.

```bash
git clone https://github.com/sahil-tilak/arm_manipulation.git
cd arm_manipulation

sudo apt install python3.12-venv     # once per machine: gives python3 the venv module
./scripts/setup.sh                   # makes .venv, installs packages, downloads the SO-101 model
source .venv/bin/activate
```

`setup.sh` downloads only the `robotstudio_so101/` folder of Menagerie, pinned to one commit, into `third_party/mujoco_menagerie/` (not committed).

## Run

```bash
python scripts/view_so101.py   # opens the SO-101 in the MuJoCo viewer
pytest                         # runs all tests
```

The control-loop scripts are listed under [MuJoCo control loop](#run-it).

## Layout

| Path | What |
|---|---|
| `arm_kinematics/arm_kinematics/chain.py` | `Joint` and `Chain`: the arm description, plus frame conventions |
| `arm_kinematics/arm_kinematics/fk.py` | `forward_kinematics`, `rotation_about_axis` |
| `arm_kinematics/arm_kinematics/jacobian.py` | `position_jacobian` |
| `arm_kinematics/arm_kinematics/ik.py` | `solve_ik` (damped least squares with restarts) |
| `arm_kinematics/arm_kinematics/control_loop.py` | The control loop: `next_waypoint`, `control_tick`, `check_arrival`, `run_trial` |
| `arm_kinematics/arm_kinematics/experiment.py` | Goal generator, tol formula, pass rule |
| `arm_kinematics/arm_kinematics/mujoco_chain.py` | Builds a `Chain` from a MuJoCo model |
| `arm_kinematics/arm_kinematics/mujoco_sim.py` | MuJoCo wrapper for the loop (reset, command, step, read tip) |
| `arm_kinematics/test/` | Tests |
| `scripts/` | Setup, model download, viewer, control-loop scripts |
| `results/` | Calibration and test-run CSVs of the control loop |
| `NOTES.md` | IK and control-loop pass rules, calibration |
| `DECISIONS.md` | Design decisions: what, why, cost |

## Notes

- If ROS 2 is sourced in your shell (`~/.bashrc`), its Python folders leak into the venv through `PYTHONPATH`. `pytest.ini` turns off pytest plugin auto-loading so ROS's pytest plugins don't break the tests.
- This repo can sit inside a colcon workspace. `.venv/` and `third_party/` hold a `COLCON_IGNORE` file, so `colcon build` skips them.
