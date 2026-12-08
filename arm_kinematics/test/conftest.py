from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SO101_SCENE = (
    REPO_ROOT / "third_party" / "mujoco_menagerie" / "robotstudio_so101" / "scene.xml"
)

# The point on the SO-101 used as "the gripper point" (a site on the wrist_roll body).
GRIPPER_SITE = "gripperframe"


@pytest.fixture(scope="session")
def so101_model():
    import mujoco  # imported here so the planar tests never need mujoco

    if not SO101_SCENE.exists():
        pytest.fail(f"SO-101 model not found at {SO101_SCENE}. Run ./scripts/fetch_so101.sh")
    return mujoco.MjModel.from_xml_path(str(SO101_SCENE))
