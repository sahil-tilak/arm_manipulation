"""The test: 25 targets, headless, one CSV row per trial, then PASS or FAIL.

Run once:  python scripts/mujoco_test_run.py --tol-mm N     (N from mujoco_calibrate.py)
Writes results/mujoco_test_run.csv and never overwrites it.
"""
import argparse

from _common import TEST_CSV, make_sim, print_table, refuse_overwrite, run_goals, write_csv
from arm_kinematics.experiment import (N_TEST, PASS_MIN_REACHED, TEST_SEED, make_targets,
                                       passed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tol-mm", type=int, required=True, help="arrival tolerance, whole mm")
    args = parser.parse_args()
    if args.tol_mm <= 0:
        parser.error("--tol-mm must be a positive whole number")

    refuse_overwrite(TEST_CSV)
    sim = make_sim()
    goals, _ = make_targets(sim.chain, N_TEST, TEST_SEED, sim.tip())
    results, at_limit = run_goals(sim, goals, tol=args.tol_mm / 1000)

    write_csv(TEST_CSV, goals, results, at_limit)
    print(f"seed = {TEST_SEED}, tol = {args.tol_mm} mm")
    print_table(goals, results, at_limit)
    n_reached = sum(r.reached for r in results)
    verdict = "PASS" if passed(n_reached) else "FAIL"
    print(f"{verdict}: {n_reached}/{N_TEST} reached (need {PASS_MIN_REACHED})")
    print(f"written: {TEST_CSV}")


if __name__ == "__main__":
    main()
