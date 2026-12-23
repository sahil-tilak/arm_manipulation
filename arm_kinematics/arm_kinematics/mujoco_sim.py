"""The simulator side of the control loop: one arm in MuJoCo with position actuators.

``ArmSim`` offers the five methods that control_loop.run_trial uses: reset, tip, qvel,
set_ctrl, step_tick. Actuators are matched to the chain's joints BY NAME. Actuators whose
joint is not in the chain (the SO-101 jaw) keep their home command.

Home pose = the model's default pose (``qpos0``). The SO-101 scene has no keyframe.
"""
import mujoco
import numpy as np

from arm_kinematics.control_loop import CONTROL_DT
from arm_kinematics.mujoco_chain import chain_from_mujoco


class ArmSim:
    def __init__(self, scene_path, tip_site: str, control_dt: float = CONTROL_DT):
        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.data = mujoco.MjData(self.model)
        self.chain = chain_from_mujoco(self.model, tip_site)
        self._site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, tip_site)

        timestep = self.model.opt.timestep
        self.n_substeps = round(control_dt / timestep)
        if self.n_substeps < 1 or not np.isclose(self.n_substeps * timestep, control_dt):
            raise ValueError(
                f"control_dt {control_dt} s is not a whole number of physics steps ({timestep} s)"
            )

        # Which joint does each actuator drive?
        joint_ids = []
        for a in range(self.model.nu):
            if self.model.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
                raise ValueError(f"Actuator {a} does not drive a joint")
            joint_ids.append(int(self.model.actuator_trnid[a, 0]))
        names = [self.model.joint(j).name for j in joint_ids]
        if len(set(names)) != len(names):
            raise ValueError(f"Two actuators drive the same joint: {names}")
        actuator_of = {name: a for a, name in enumerate(names)}

        missing = [j.name for j in self.chain.joints if j.name not in actuator_of]
        if missing:
            raise ValueError(f"No actuator for chain joints: {missing}")
        # Actuator ids in chain order.
        self.chain_actuators = np.array([actuator_of[j.name] for j in self.chain.joints])

        # qpos / qvel addresses of every actuated joint, in actuator order.
        self._qposadr = self.model.jnt_qposadr[joint_ids].copy()
        self._dofadr = self.model.jnt_dofadr[joint_ids].copy()

        self.reset()

    @property
    def home_q(self) -> np.ndarray:
        """Home command for the chain's joints, in chain order."""
        return self.model.qpos0[self._qposadr[self.chain_actuators]].copy()

    @property
    def time(self) -> float:
        return float(self.data.time)

    def reset(self) -> np.ndarray:
        """Fresh start at home. Every actuator (jaw too) is commanded to hold its home angle,
        because data.ctrl is 0 after a reset and a non-zero home would make the arm leap.
        """
        mujoco.mj_resetData(self.model, self.data)
        self.data.ctrl[:] = self.model.qpos0[self._qposadr]
        mujoco.mj_forward(self.model, self.data)
        return self.home_q

    def tip(self) -> np.ndarray:
        """MuJoCo's own tool-point position (not our FK)."""
        return self.data.site_xpos[self._site_id].copy()

    def qvel(self) -> np.ndarray:
        """Speeds of all actuated joints, rad/s, in actuator order."""
        return self.data.qvel[self._dofadr].copy()

    def set_ctrl(self, q_cmd) -> None:
        q_cmd = np.asarray(q_cmd, dtype=float)
        if q_cmd.shape != (self.chain.n_joints,):
            raise ValueError(f"q_cmd must have shape ({self.chain.n_joints},), got {q_cmd.shape}")
        if not np.all(np.isfinite(q_cmd)):
            raise ValueError(f"q_cmd has non-finite values: {q_cmd}")
        self.data.ctrl[self.chain_actuators] = q_cmd

    def step_tick(self) -> None:
        mujoco.mj_step(self.model, self.data, nstep=self.n_substeps)
        # mj_step computes positions BEFORE it integrates, so site_xpos is one physics step
        # old here. Recompute, so tip() matches the current joint angles.
        mujoco.mj_kinematics(self.model, self.data)
