# arm_manipulation

Learning repo for robot-arm kinematics (FK, Jacobian, IK) on the SO-101 arm in MuJoCo.
Later: ROS 2 packages (a Gazebo arm from the MOGI-ROS course) are added here, and a ROS node imports the IK code.

## Environment
- WSL2, Ubuntu 24.04, ROS 2 Jazzy (sourced in `~/.bashrc`), no GPU. GUI works through WSLg.
- Python only. System pip is blocked, so everything runs in `.venv/` (made by `scripts/setup.sh`).
- This repo lives inside `~/ros2_ws/src/`, next to the diffdrive package (its own repo).

## Who writes what
- The user writes the maths: FK body, rotation helpers, Jacobian, IK. Never write these bodies for them.
  Give hints and skeletons only.
- Never edit a test to make it pass. If a test looks wrong, say so and ask.
- Claude writes the environment, model loading, viewer, chain builder, tests and docs.

## Design rules
- Kinematics must be generic: it takes a `Chain` (each joint's fixed offset from its parent + rotation axis),
  never hard-coded SO-101 numbers. The same code must later run on the MOGI 4-joint arm, built from its URDF.
- `arm_kinematics/arm_kinematics/chain.py`, `fk.py`, `jacobian.py`, `ik.py`, `control_loop.py` and `experiment.py` import
  numpy and the standard library only. Only `mujoco_chain.py` and `mujoco_sim.py` import mujoco. Reason: a ROS node under system Python (numpy 1.26) must import them.
  Keep code working on both numpy 1.26 and 2.x.
- Conventions (units, `T_a_b`, joint frames) are written in `chain.py`. Follow them.
- The package folder `arm_kinematics/` follows the ROS 2 Python layout, so Week 5 only adds `package.xml` and `setup.py`.

## Workspace safety
- Touch nothing outside this repo. The diffdrive results must stay reproducible.
- Keep a `COLCON_IGNORE` file in `.venv/` and `third_party/` so `colcon build` skips them.
- No `setup.py`, `setup.cfg`, `pyproject.toml` or `package.xml` until the Week 5 ROS work. Colcon can mistake them for packages.
- Check with `cd ~/ros2_ws && colcon list`: the package list must not change.
- MuJoCo Menagerie is never committed. `scripts/fetch_so101.sh` downloads only `robotstudio_so101/`, pinned to one commit.

## Commands
- Setup (once): `sudo apt install python3.12-venv`, then `./scripts/setup.sh`
- Activate: `source .venv/bin/activate`
- Tests: `pytest` (`pytest.ini` turns off plugin auto-loading, because ROS's pytest plugins leak in through `PYTHONPATH`)
- Viewer: `python scripts/view_so101.py`
- Control loop: `python scripts/mujoco_demo.py` (one goal, viewer), `python scripts/mujoco_calibrate.py`,
  `python scripts/mujoco_test_run.py --tol-mm N`. The last two write `results/` and never overwrite. Only the user runs them.

## Git
- No commits or pushes. The user commits by hand.
