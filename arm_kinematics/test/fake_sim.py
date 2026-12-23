"""A stand-in for ArmSim with no physics, so the loop can be tested exactly.

The servo is perfect: one step_tick after a command, the tip is FK of that command.
It has only the five methods run_trial is allowed to use.
"""
import numpy as np

from arm_kinematics.fk import forward_kinematics


class FakeSim:
    def __init__(self, chain, qvel: float = 0.0, tip_offset=(0.0, 0.0, 0.0)):
        self._chain = chain
        self._home = np.zeros(chain.n_joints)
        self._qvel = qvel  # every joint reports this speed
        self._tip_offset = np.array(tip_offset, dtype=float)  # "sag": measured tip != FK
        self._ctrl = self._home.copy()
        self._q = self._home.copy()
        self.calls = []  # method names, in order
        self.commands = []  # every q_cmd sent

    def reset(self):
        self.calls.append("reset")
        self._ctrl = self._home.copy()
        self._q = self._home.copy()
        return self._home.copy()

    def tip(self):
        self.calls.append("tip")
        return forward_kinematics(self._chain, self._q)[:3, 3] + self._tip_offset

    def qvel(self):
        self.calls.append("qvel")
        return np.full(self._chain.n_joints + 1, self._qvel)  # arm joints + jaw

    def set_ctrl(self, q_cmd):
        self.calls.append("set_ctrl")
        self._ctrl = np.array(q_cmd, dtype=float)
        self.commands.append(self._ctrl.copy())

    def step_tick(self):
        self.calls.append("step_tick")
        self._q = self._ctrl.copy()
