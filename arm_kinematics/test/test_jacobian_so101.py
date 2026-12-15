"""Your position Jacobian on the SO-101, checked two ways at random joint configurations:
against finite differences of your FK, and against MuJoCo's own Jacobian.

These fail with NotImplementedError until you write position_jacobian.
"""
import mujoco
import numpy as np
import pytest

from arm_kinematics.fk import forward_kinematics
from arm_kinematics.jacobian import position_jacobian
from arm_kinematics.mujoco_chain import chain_from_mujoco
from conftest import GRIPPER_SITE

SEEDS = range(5)

# Central difference step (rad). Larger steps add truncation error (grows as step^2),
# smaller steps add rounding error (grows as 1/step).
FD_STEP = 1e-5
# Finite differences are an approximation: the error at FD_STEP is about 1e-11.
FD_ATOL = 1e-8
# MuJoCo's Jacobian is an exact formula, like yours: only rounding separates them.
MUJOCO_ATOL = 1e-9


def _random_q(chain, seed):
    rng = np.random.default_rng(seed)
    lower = np.array([j.lower for j in chain.joints])
    upper = np.array([j.upper for j in chain.joints])
    return rng.uniform(lower, upper)


def _finite_difference_jacobian(chain, q):
    J = np.zeros((3, chain.n_joints))
    for i in range(chain.n_joints):
        dq = np.zeros(chain.n_joints)
        dq[i] = FD_STEP
        p_plus = forward_kinematics(chain, q + dq)[:3, 3]
        p_minus = forward_kinematics(chain, q - dq)[:3, 3]
        J[:, i] = (p_plus - p_minus) / (2 * FD_STEP)
    return J


def _mujoco_jacobian(model, chain, q):
    data = mujoco.MjData(model)
    for joint, angle in zip(chain.joints, q):
        data.qpos[model.joint(joint.name).qposadr[0]] = angle
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)  # mj_jacSite needs this as well

    jacp = np.zeros((3, model.nv))  # one column per joint of the whole model
    mujoco.mj_jacSite(model, data, jacp, None, model.site(GRIPPER_SITE).id)
    # Keep the chain's joints, in the chain's order (drops the gripper jaw).
    return jacp[:, [model.joint(j.name).dofadr[0] for j in chain.joints]]


@pytest.mark.parametrize("seed", SEEDS)
def test_matches_finite_difference(so101_model, seed):
    chain = chain_from_mujoco(so101_model, GRIPPER_SITE)
    q = _random_q(chain, seed)
    expected = _finite_difference_jacobian(chain, q)

    J = position_jacobian(chain, q)
    assert J.shape == (3, chain.n_joints)
    np.testing.assert_allclose(J, expected, rtol=0, atol=FD_ATOL)


@pytest.mark.parametrize("seed", SEEDS)
def test_matches_mujoco(so101_model, seed):
    chain = chain_from_mujoco(so101_model, GRIPPER_SITE)
    q = _random_q(chain, seed)
    expected = _mujoco_jacobian(so101_model, chain, q)

    J = position_jacobian(chain, q)
    assert J.shape == (3, chain.n_joints)
    np.testing.assert_allclose(J, expected, rtol=0, atol=MUJOCO_ATOL)
