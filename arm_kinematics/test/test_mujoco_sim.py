"""The sim wrapper around MuJoCo: reset, actuator mapping, timing, measurements."""
import mujoco
import numpy as np
import pytest

from arm_kinematics.mujoco_sim import ArmSim
from conftest import GRIPPER_SITE, SO101_SCENE


@pytest.fixture(scope="module")
def shared_sim(so101_model):  # so101_model: gives the "run fetch_so101.sh" message
    return ArmSim(SO101_SCENE, GRIPPER_SITE)


@pytest.fixture
def sim(shared_sim):
    shared_sim.reset()
    return shared_sim


def run(sim, seconds):
    for _ in range(round(seconds / 0.02)):
        sim.step_tick()


def joint_angles(sim):
    return np.array([sim.data.joint(j.name).qpos[0] for j in sim.chain.joints])


def test_four_physics_steps_per_tick(sim):
    assert sim.n_substeps == 4


def test_control_dt_must_be_whole_physics_steps():
    with pytest.raises(ValueError):
        ArmSim(SO101_SCENE, GRIPPER_SITE, control_dt=0.012)


def test_actuators_are_matched_by_name(sim):
    names = [sim.model.actuator(int(a)).name for a in sim.chain_actuators]
    assert names == [j.name for j in sim.chain.joints]
    jaw = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
    assert jaw >= 0 and jaw not in sim.chain_actuators


def test_reset_restores_home_and_holds_it(sim):
    sim.set_ctrl(np.full(sim.chain.n_joints, 0.3))
    run(sim, 0.2)
    home = sim.reset()
    np.testing.assert_array_equal(sim.data.qpos, sim.model.qpos0)
    np.testing.assert_array_equal(sim.data.qvel, 0.0)
    assert sim.time == 0.0
    assert sim.data.ctrl.shape == (6,)
    np.testing.assert_array_equal(sim.data.ctrl, sim.model.qpos0)
    np.testing.assert_array_equal(home, np.zeros(sim.chain.n_joints))


def test_set_ctrl_writes_only_the_arm_actuators(sim):
    jaw = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
    sim.data.ctrl[jaw] = 0.3
    q = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    sim.set_ctrl(q)
    np.testing.assert_array_equal(sim.data.ctrl[sim.chain_actuators], q)
    assert sim.data.ctrl[jaw] == 0.3


@pytest.mark.parametrize("bad", [np.zeros(6), np.array([0, 0, np.nan, 0, 0])], ids=["shape", "nan"])
def test_set_ctrl_rejects_bad_commands(sim, bad):
    with pytest.raises(ValueError):
        sim.set_ctrl(bad)


def test_step_tick_advances_20_ms(sim):
    sim.step_tick()
    assert sim.time == pytest.approx(0.02)


def test_tip_is_current_after_a_step(sim):
    sim.set_ctrl(np.array([0.3, -0.3, 0.3, 0.3, 0.3]))
    run(sim, 0.06)  # still moving, so a stale position would show
    fresh = mujoco.MjData(sim.model)
    fresh.qpos[:] = sim.data.qpos
    mujoco.mj_forward(sim.model, fresh)
    np.testing.assert_allclose(sim.tip(), fresh.site(GRIPPER_SITE).xpos, atol=1e-12)


def test_measurements_are_copies(sim):
    sim.set_ctrl(np.full(sim.chain.n_joints, 0.3))
    sim.step_tick()
    tip, qvel = sim.tip(), sim.qvel()
    assert qvel.shape == (6,)
    tip[:] = 0.0
    qvel[:] = 0.0
    assert np.any(sim.tip() != 0.0) and np.any(sim.qvel() != 0.0)


def test_holding_home_stays_still(sim):
    start = sim.tip()
    run(sim, 1.0)
    assert np.linalg.norm(sim.tip() - start) < 0.001
    assert np.max(np.abs(sim.qvel())) < 1e-3


@pytest.mark.parametrize("index", range(5))
def test_each_command_moves_its_own_joint(sim, index):
    q = sim.reset()
    q[index] += 0.2
    sim.set_ctrl(q)
    run(sim, 1.0)
    np.testing.assert_allclose(joint_angles(sim), q, atol=0.02)


def test_same_commands_give_the_same_tip(sim):
    tips = []
    for _ in range(2):
        sim.reset()
        sim.set_ctrl(np.array([0.3, -0.3, 0.3, 0.3, 0.3]))
        run(sim, 0.5)
        tips.append(sim.tip())
    np.testing.assert_array_equal(tips[0], tips[1])
