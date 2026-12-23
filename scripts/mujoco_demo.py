"""Watch one trial in the MuJoCo viewer. The goal is the green sphere.

Run:  python scripts/mujoco_demo.py                    (default goal)
      python scripts/mujoco_demo.py --goal 0.3 0.1 0.2
Close the viewer window to quit.
"""
import argparse
import time

import numpy as np

from _common import make_sim
from arm_kinematics.control_loop import CONTROL_DT, run_trial
from arm_kinematics.experiment import DEMO_Q
from arm_kinematics.fk import forward_kinematics
from arm_kinematics.mujoco_sim import ArmSim


class ViewerClosed(Exception):
    pass


class ViewedSim(ArmSim):
    """ArmSim that also updates a passive viewer, at about real time."""

    viewer = None
    _next_time = 0.0

    def reset(self):
        if self.viewer is None:  # ArmSim.__init__ calls reset before the viewer exists
            return super().reset()
        with self.viewer.lock():  # the viewer thread reads data: don't change it under its feet
            home = super().reset()
        self.viewer.sync()
        self._next_time = time.monotonic()
        return home

    def set_ctrl(self, q_cmd):
        with self.viewer.lock():
            super().set_ctrl(q_cmd)

    def step_tick(self):
        if not self.viewer.is_running():
            raise ViewerClosed
        with self.viewer.lock():
            super().step_tick()
        self.viewer.sync()
        self._next_time += CONTROL_DT
        wait = self._next_time - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        else:
            self._next_time = time.monotonic()  # too slow: don't try to catch up


def add_goal_marker(viewer, goal) -> None:
    import mujoco

    with viewer.lock():
        mujoco.mjv_initGeom(
            viewer.user_scn.geoms[0],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([0.006, 0.0, 0.0]),
            pos=np.asarray(goal, dtype=float),
            mat=np.eye(3).flatten(),
            rgba=np.array([0.1, 0.9, 0.2, 0.8], dtype=np.float32),
        )
        viewer.user_scn.ngeom = 1
    viewer.sync()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--goal", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="goal in metres (default: a fixed point in front of the arm)")
    parser.add_argument("--tol-mm", type=float, default=5.0, help="arrival tolerance (default 5)")
    args = parser.parse_args()

    import mujoco.viewer

    sim = make_sim(ViewedSim)
    goal = (np.array(args.goal) if args.goal is not None
            else forward_kinematics(sim.chain, DEMO_Q)[:3, 3])

    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        sim.viewer = viewer
        add_goal_marker(viewer, goal)
        try:
            r = run_trial(sim, sim.chain, goal, args.tol_mm / 1000)
            print(f"goal {np.round(goal, 3)} m: {r.status}, error {r.final_error * 1000:.2f} mm, "
                  f"settle time {r.settle_time} s, IK misses {r.ik_misses}, ticks {r.ticks}")
            print("Close the viewer window to quit.")
            while True:  # hold the last command until the window is closed
                sim.step_tick()
        except ViewerClosed:
            pass


if __name__ == "__main__":
    main()
