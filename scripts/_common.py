"""Shared by the MuJoCo control-loop scripts. Not run on its own."""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# There is no setup.py yet (see CLAUDE.md), so put the package folder on the path by hand.
sys.path.insert(0, str(ROOT / "arm_kinematics"))

from arm_kinematics.control_loop import run_trial  # noqa: E402
from arm_kinematics.mujoco_sim import ArmSim  # noqa: E402

SCENE = ROOT / "third_party" / "mujoco_menagerie" / "robotstudio_so101" / "scene.xml"
TIP_SITE = "gripperframe"
CALIBRATION_CSV = ROOT / "results" / "mujoco_calibration.csv"
TEST_CSV = ROOT / "results" / "mujoco_test_run.csv"
LIMIT_MARGIN = 0.01  # rad, "at a limit" = this close to it (or past it)


def make_sim(cls=ArmSim):
    if not SCENE.exists():
        raise SystemExit(f"Model not found: {SCENE}\nRun ./scripts/fetch_so101.sh first.")
    return cls(SCENE, TIP_SITE)


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"{path} already exists. The pass rule says no re-runs, so it is kept.")


def final_joint_angles(sim) -> np.ndarray:
    """Measured angles of the chain's joints (MuJoCo qpos, not the command), chain order."""
    return np.array([sim.data.joint(j.name).qpos[0] for j in sim.chain.joints])


def joints_at_limit(chain, q, margin: float = LIMIT_MARGIN) -> list[str]:
    """Names of the chain joints within ``margin`` rad of a limit, or past it. Chain order."""
    return [j.name for j, angle in zip(chain.joints, q)
            if angle <= j.lower + margin or angle >= j.upper - margin]


def run_goals(sim, goals, tol):
    """One trial per goal, each from a fresh reset (run_trial resets).

    Returns (results, at_limit). at_limit[i] lists the joints near a limit at the end of
    trial i. It is read right after the trial, before the next reset.
    """
    results, at_limit = [], []
    for goal in goals:
        results.append(run_trial(sim, sim.chain, goal, tol))
        at_limit.append(joints_at_limit(sim.chain, final_joint_angles(sim)))
    return results, at_limit


def _rows(goals, results, at_limit, extra_speed):
    header = ["trial", "goal_x_m", "goal_y_m", "goal_z_m", "reached", "final_error_mm",
              "settle_time_s", "ik_misses", "ramp_ticks", "ticks"]
    if extra_speed:
        header.append("final_speed_rad_s")
    header.append("joints_at_limit")
    rows = [header]
    for i, (goal, r, names) in enumerate(zip(goals, results, at_limit), start=1):
        row = [i, *(f"{v:.4f}" for v in goal), "yes" if r.reached else "no",
               f"{r.final_error * 1000:.3f}",
               "" if r.settle_time is None else f"{r.settle_time:.2f}",
               r.ik_misses, r.ramp_ticks, r.ticks]
        if extra_speed:
            row.append(f"{r.final_speed:.5f}")
        row.append(";".join(names))
        rows.append(row)
    return rows


def write_csv(path: Path, goals, results, at_limit, extra_speed: bool = False) -> None:
    """One row per trial. Fails if the file exists (mode "x")."""
    path.parent.mkdir(exist_ok=True)
    with open(path, "x", newline="") as f:
        csv.writer(f).writerows(_rows(goals, results, at_limit, extra_speed))


def print_table(goals, results, at_limit, extra_speed: bool = False) -> None:
    rows = [[str(v) for v in row] for row in _rows(goals, results, at_limit, extra_speed)]
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  ".join(v.rjust(w) for v, w in zip(row, widths)))
