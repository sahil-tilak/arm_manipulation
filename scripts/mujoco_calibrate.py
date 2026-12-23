"""Calibration: measure the settled tip error on 3 targets and get tol by the formula.

Run once:  python scripts/mujoco_calibrate.py
Writes results/mujoco_calibration.csv and never overwrites it.
"""
import argparse

from _common import (CALIBRATION_CSV, make_sim, print_table, refuse_overwrite, run_goals,
                     write_csv)
from arm_kinematics.control_loop import SPEED_TOL
from arm_kinematics.experiment import (CALIBRATION_SEED, N_CALIBRATION, make_targets,
                                       tol_from_calibration)


def main() -> None:
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    refuse_overwrite(CALIBRATION_CSV)
    sim = make_sim()
    goals, _ = make_targets(sim.chain, N_CALIBRATION, CALIBRATION_SEED, sim.tip())
    # tol = 0 can never be met, so each trial runs to ramp end + 3 s.
    results, at_limit = run_goals(sim, goals, tol=0.0)

    write_csv(CALIBRATION_CSV, goals, results, at_limit,
              extra_speed=True)  # written first: keep evidence
    print(f"seed = {CALIBRATION_SEED}")
    print_table(goals, results, at_limit, extra_speed=True)
    print(f"written: {CALIBRATION_CSV}")

    moving = [i for i, r in enumerate(results, start=1) if not r.final_speed < SPEED_TOL]
    if moving:
        raise SystemExit(f"STOP: not settled 3 s after the ramp, trial(s) {moving}")

    errors = [r.final_error for r in results]
    print(f"worst settled error: {max(errors) * 1000:.3f} mm")
    try:
        tol = tol_from_calibration(errors)
    except ValueError as err:
        raise SystemExit(f"STOP: {err}")
    tol_mm = round(tol * 1000)
    print(f"tol = {tol_mm} mm")
    print(f"next:  python scripts/mujoco_test_run.py --tol-mm {tol_mm}")


if __name__ == "__main__":
    main()
