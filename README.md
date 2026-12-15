# arm_manipulation

Forward kinematics, Jacobian and inverse kinematics for robot arms, checked against MuJoCo.
First arm: SO-101 (from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)).

Tested on WSL2, Ubuntu 24.04, Python 3.12.

## Set up from a fresh clone

```bash
git clone git@github.com:sahil-tilak/arm_manipulation.git
cd arm_manipulation

sudo apt install python3.12-venv     # once per machine: gives python3 the venv module
./scripts/setup.sh                   # makes .venv, installs packages, downloads the SO-101 model
source .venv/bin/activate
```

`setup.sh` downloads only the `robotstudio_so101/` folder of Menagerie, pinned to one commit,
into `third_party/mujoco_menagerie/` (not committed).

## Run

```bash
python scripts/view_so101.py   # opens the SO-101 in the MuJoCo viewer
pytest                         # runs all tests
```

## What `pytest` should show right now

- `test_chain_from_mujoco.py`, `test_fk_planar.py` and `test_fk_so101.py` (20 tests): pass.
- `test_jacobian_planar.py` (2 tests) and `test_jacobian_so101.py` (10 tests): **fail on purpose** with
  `NotImplementedError`, until `position_jacobian` in `arm_kinematics/arm_kinematics/jacobian.py` is written.

## Layout

| Path | What |
|---|---|
| `arm_kinematics/arm_kinematics/chain.py` | `Joint` and `Chain`: the arm description (offsets + axes), plus frame conventions |
| `arm_kinematics/arm_kinematics/fk.py` | `forward_kinematics` (written by hand) |
| `arm_kinematics/arm_kinematics/jacobian.py` | `position_jacobian` (to be written by hand) |
| `arm_kinematics/arm_kinematics/mujoco_chain.py` | Builds a `Chain` from a MuJoCo model |
| `arm_kinematics/test/` | Tests |
| `scripts/` | Setup, model download, viewer |

The gripper point used in the SO-101 tests is the site `gripperframe`.

## Notes

- If you have ROS 2 sourced in your shell (`~/.bashrc`), its Python folders leak into the venv through
  `PYTHONPATH`. `pytest.ini` turns off pytest plugin auto-loading so ROS's pytest plugins do not break the tests.
- This repo can sit inside a colcon workspace. `.venv/` and `third_party/` hold a `COLCON_IGNORE` file,
  so `colcon build` skips them.
