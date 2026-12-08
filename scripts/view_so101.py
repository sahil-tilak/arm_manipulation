"""Open the SO-101 scene in the interactive MuJoCo viewer.

Run from anywhere:  python scripts/view_so101.py
Tip: in the viewer, the right-hand panel has sliders for each joint under "Control".
"""
from pathlib import Path

import mujoco
import mujoco.viewer

SCENE = (
    Path(__file__).resolve().parents[1]
    / "third_party" / "mujoco_menagerie" / "robotstudio_so101" / "scene.xml"
)


def main() -> None:
    if not SCENE.exists():
        raise SystemExit(f"Model not found: {SCENE}\nRun ./scripts/fetch_so101.sh first.")
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
