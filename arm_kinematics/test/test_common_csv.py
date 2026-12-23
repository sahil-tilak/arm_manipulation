"""The joints_at_limit column of the calibration / test CSV (scripts/_common.py)."""
import csv
import sys

import numpy as np
import pytest

from arm_kinematics.chain import Chain, Joint
from arm_kinematics.control_loop import FAILED, REACHED, TrialResult
from arm_kinematics.mujoco_sim import ArmSim
from conftest import GRIPPER_SITE, REPO_ROOT, SO101_SCENE

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import _common  # noqa: E402


def two_joint_chain():
    z = np.array([0.0, 0.0, 1.0])
    return Chain(
        joints=(Joint("a", np.eye(4), z, -1.0, 1.0), Joint("b", np.eye(4), z, -2.0, 2.0)),
        tool=np.eye(4),
    )


def result(status=REACHED):
    return TrialResult(status=status, final_error=0.002, settle_time=0.5, ik_misses=0,
                       ramp_ticks=60, ticks=70, final_speed=0.01)


@pytest.mark.parametrize(
    "q, expected",
    [
        ([-1.0, 0.0], ["a"]),  # exactly at a lower limit
        ([0.0, 2.0 - 0.009], ["b"]),  # 0.009 inside: counts
        ([0.0, 2.0 - 0.011], []),  # 0.011 inside: does not
        ([1.0 + 0.05, 0.0], ["a"]),  # past the upper limit (MuJoCo limits are soft)
        ([0.3, -0.7], []),  # middle
        ([1.0, -2.0], ["a", "b"]),  # both, in chain order
    ],
    ids=["at_lower", "inside_0.009", "inside_0.011", "past_upper", "middle", "both"],
)
def test_joints_at_limit(q, expected):
    assert _common.joints_at_limit(two_joint_chain(), np.array(q)) == expected


def test_run_goals_reads_measured_angles_after_each_trial(so101_model, monkeypatch):
    sim = ArmSim(SO101_SCENE, GRIPPER_SITE)
    upper = {j.name: j.upper for j in sim.chain.joints}
    to_push = iter(["shoulder_pan", "shoulder_lift", None])

    def fake_run_trial(sim, chain, goal, tol):
        sim.reset()
        name = next(to_push)
        if name is not None:
            sim.data.joint(name).qpos[0] = upper[name]  # the command (ctrl) stays at home
        return result()

    monkeypatch.setattr(_common, "run_trial", fake_run_trial)
    results, at_limit = _common.run_goals(sim, np.zeros((3, 3)), tol=0.005)
    assert len(results) == 3
    # Home is 0 for every joint, so a name only shows up where the stand-in moved it.
    assert at_limit == [["shoulder_pan"], ["shoulder_lift"], []]


@pytest.mark.parametrize("extra_speed", [False, True])
def test_csv_has_joints_at_limit_as_last_column(tmp_path, extra_speed):
    goals = np.array([[0.1, 0.2, 0.3], [0.2, 0.1, 0.4]])
    results = [result(REACHED), result(FAILED)]
    path = tmp_path / "out.csv"
    _common.write_csv(path, goals, results, [[], ["elbow_flex", "wrist_flex"]],
                      extra_speed=extra_speed)

    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        header = reader.fieldnames
    assert header[-1] == "joints_at_limit"
    if extra_speed:
        assert header[-2] == "final_speed_rad_s"
    assert [r["joints_at_limit"] for r in rows] == ["", "elbow_flex;wrist_flex"]
