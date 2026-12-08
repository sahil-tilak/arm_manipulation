"""Your FK vs MuJoCo's own position of the gripper point, at random joint configurations.

These fail with NotImplementedError until you write forward_kinematics.
"""
import mujoco
import numpy as np
import pytest

from arm_kinematics.fk import forward_kinematics
from arm_kinematics.mujoco_chain import chain_from_mujoco
from conftest import GRIPPER_SITE


@pytest.mark.parametrize("seed", range(10))
def test_gripper_point_matches_mujoco(so101_model, seed):
    model = so101_model
    chain = chain_from_mujoco(model, GRIPPER_SITE)

    rng = np.random.default_rng(seed)
    lower = np.array([j.lower for j in chain.joints])
    upper = np.array([j.upper for j in chain.joints])
    q = rng.uniform(lower, upper)

    # MuJoCo's answer. Joints that are not in the chain (the gripper jaw) stay at 0.
    data = mujoco.MjData(model)
    for joint, angle in zip(chain.joints, q):
        data.qpos[model.joint(joint.name).qposadr[0]] = angle
    mujoco.mj_kinematics(model, data)
    expected = data.site_xpos[model.site(GRIPPER_SITE).id]

    T = forward_kinematics(chain, q)
    np.testing.assert_allclose(T[:3, 3], expected, atol=1e-6)
