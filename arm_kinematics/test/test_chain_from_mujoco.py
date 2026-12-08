"""Checks on the chain builder (mine, not yours). These pass without any FK."""
import re

import mujoco
import numpy as np
import pytest

from arm_kinematics.mujoco_chain import chain_from_mujoco
from conftest import GRIPPER_SITE

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def _is_rigid(T):
    R = T[:3, :3]
    return (
        T.shape == (4, 4)
        and np.allclose(R @ R.T, np.eye(3), atol=1e-9)
        and np.isclose(np.linalg.det(R), 1.0)
        and np.allclose(T[3], [0, 0, 0, 1])
    )


def test_mujoco_version_is_new_enough():
    version = tuple(int(x) for x in re.findall(r"\d+", mujoco.__version__)[:3])
    assert version >= (3, 1, 3)


def test_joint_names_and_order(so101_model):
    chain = chain_from_mujoco(so101_model, GRIPPER_SITE)
    assert [j.name for j in chain.joints] == ARM_JOINTS  # jaw joint "gripper" is not on the path


def test_axes_are_unit_length(so101_model):
    chain = chain_from_mujoco(so101_model, GRIPPER_SITE)
    for joint in chain.joints:
        assert np.isclose(np.linalg.norm(joint.axis), 1.0)


def test_origins_and_tool_are_rigid_transforms(so101_model):
    chain = chain_from_mujoco(so101_model, GRIPPER_SITE)
    for joint in chain.joints:
        assert _is_rigid(joint.origin), joint.name
    assert _is_rigid(chain.tool)


def test_limits_match_model(so101_model):
    chain = chain_from_mujoco(so101_model, GRIPPER_SITE)
    for joint in chain.joints:
        lo, hi = so101_model.joint(joint.name).range
        assert (joint.lower, joint.upper) == (lo, hi)


def test_zero_configuration_matches_mujoco(so101_model):
    """At q = 0 no rotation is needed: just multiply the fixed offsets together."""
    chain = chain_from_mujoco(so101_model, GRIPPER_SITE)
    T = np.eye(4)
    for joint in chain.joints:
        T = T @ joint.origin
    T = T @ chain.tool

    data = mujoco.MjData(so101_model)
    mujoco.mj_kinematics(so101_model, data)
    site = so101_model.site(GRIPPER_SITE).id
    np.testing.assert_allclose(T[:3, 3], data.site_xpos[site], atol=1e-9)
    np.testing.assert_allclose(T[:3, :3], data.site_xmat[site].reshape(3, 3), atol=1e-9)


def test_unknown_site_raises(so101_model):
    with pytest.raises(ValueError, match="No site named"):
        chain_from_mujoco(so101_model, "does_not_exist")
