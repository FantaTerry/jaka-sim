"""Offline tagged desk and rack scene for the standard JAKA S5."""

from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
import jaka_s5_sim as s5

HERE = Path(__file__).resolve().parent
SCENE = HERE / "scene.xml"
ITEMS = ("sealed", "open", "slot", "tote")


def load_model(path=SCENE):
    """Resolve assets via Python even on non-ASCII Windows paths."""
    root = ET.parse(path).getroot()
    files = {}
    for mesh in root.findall("asset/mesh[@file]"):
        src = Path(path).parent / mesh.get("file")
        key = mesh.get("name") + src.suffix
        files[key] = src.read_bytes()
        mesh.set("file", key)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=files)


def reset(model, data, stage=None, station="A"):
    """Restore the photographed layout, optionally placing a single box at A or B."""
    if station not in ("A", "B"):
        raise ValueError(f"Unknown station {station!r}")
    if stage is not None and stage not in ITEMS:
        raise ValueError(f"Unknown object {stage!r}")
    s5.reset(model, data, "lab")
    if stage:
        q = data.joint(stage + "_free").qpos
        q[:3] = data.site("A_stage" if station == "A" else "B_center").xpos + (0, 0, 0.0002)
        q[3:] = data.body("station_" + station).xquat
        mj.mj_forward(model, data)
