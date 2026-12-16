# arm_manipulation

Forward kinematics (FK), Jacobian and inverse kinematics (IK) for robot arms, written from scratch in Python/numpy and checked against MuJoCo.
First arm: the 5-joint **SO-101** from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

Status: work in progress. Done: FK, Jacobian, IK. Next: a control loop that drives the SO-101 in MuJoCo with this IK, then a Gazebo arm and classical pick-and-place.

## Results

All 47 tests pass (`pytest`, about 10 s).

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

I wrote the FK, Jacobian and IK code, guided by comments and failing unit tests prepared with Claude Code (an AI coding assistant). Claude Code wrote the setup scripts, the MuJoCo-to-chain builder and the tests.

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

## Layout

| Path | What |
|---|---|
| `arm_kinematics/arm_kinematics/chain.py` | `Joint` and `Chain`: the arm description, plus frame conventions |
| `arm_kinematics/arm_kinematics/fk.py` | `forward_kinematics`, `rotation_about_axis` |
| `arm_kinematics/arm_kinematics/jacobian.py` | `position_jacobian` |
| `arm_kinematics/arm_kinematics/ik.py` | `solve_ik` (damped least squares with restarts) |
| `arm_kinematics/arm_kinematics/mujoco_chain.py` | Builds a `Chain` from a MuJoCo model |
| `arm_kinematics/test/` | Tests |
| `scripts/` | Setup, model download, viewer |
| `NOTES.md` | IK pass rules and calibration |

## Notes

- If ROS 2 is sourced in your shell (`~/.bashrc`), its Python folders leak into the venv through `PYTHONPATH`. `pytest.ini` turns off pytest plugin auto-loading so ROS's pytest plugins don't break the tests.
- This repo can sit inside a colcon workspace. `.venv/` and `third_party/` hold a `COLCON_IGNORE` file, so `colcon build` skips them.
