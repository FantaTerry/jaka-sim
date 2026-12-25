"""Headless numerical checks, including unsupported free objects under gravity."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from . import MODEL, SIDES, load_model, reset, set_opening, gap_mm


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def advance(m, d, seconds):
    mj.mj_step(m, d, nstep=round(seconds / m.opt.timestep))
    mj.mj_forward(m, d)
    require(np.isfinite(d.qpos).all() and not d.warning.number.any(), "Solver warning")


def blocks(widths=(32, 54)):
    # Add independent free bodies, with no support or adhesion. Start with
    # both inside faces just touching, so no fixture is needed at release.
    root = ET.parse(MODEL).getroot()
    root.remove(root.find("keyframe"))
    for side, width in zip(SIDES, widths):
        block = ET.SubElement(root.find("worldbody"), "body", name=side + "_sample")
        ET.SubElement(block, "freejoint", name=side + "_free")
        ET.SubElement(
            block,
            "geom",
            name=side + "_block",
            type="box",
            mass=".035",
            size=f"{width*.0005} .017 .015",
            rgba=".88 .52 .14 1",
        )
    m = load_model(root)
    d = mj.MjData(m)
    key = ET.parse(MODEL).find("keyframe/key[@name='walkaround']")
    q = np.fromstring(key.get("qpos"), sep=" ")
    d.qpos[: len(q)] = q
    d.ctrl[:] = np.fromstring(key.get("ctrl"), sep=" ")
    for side, width in zip(SIDES, widths):
        for finger in SIDES:
            d.joint(f"{side}_finger_{finger}_joint").qpos[0] = width * 0.0005
        set_opening(d, side, width - 4)
    mj.mj_forward(m, d)
    for side in SIDES:
        points = [d.site(f"{side}_finger_{finger}_inside").xpos for finger in SIDES]
        joint = d.joint(side + "_free")
        joint.qpos[:3] = np.mean(points, axis=0)
        joint.qpos[3:] = d.body(side + "_tool_mount").xquat
    mj.mj_forward(m, d)
    return m, d


def test_blocks():
    m, d = blocks()

    def heights():
        return np.array([d.body(side + "_sample").xpos[2] for side in SIDES])

    start = heights()
    advance(m, d, 1)
    held = heights()
    contacts = {frozenset([m.geom(c.geom1).name, m.geom(c.geom2).name]) for c in d.contact}
    for side in SIDES:
        for finger in SIDES:
            require(
                {side + "_block", f"{side}_finger_{finger}_collision_2"} in contacts,
                "Expected fingertip contact on " + side + " " + finger,
            )
        set_opening(d, side, 80)
    require(np.max(abs(start - held)) < 0.005, "Object slipped out")
    # Gravity can take the block past the lower finger on the tilted wrist.
    advance(m, d, 0.25)
    require(np.all(held - heights() > 0.05), "Object did not fall after release")
    require(
        not any("_finger_" in m.geom(i).name for c in d.contact for i in (c.geom1, c.geom2)),
        "Fingers still touching after release",
    )
    return dict(zip(SIDES, ((start - held) * 1000).round(3).tolist()))


def run():
    m = load_model()
    d = mj.MjData(m)
    require((m.nq, m.nu, m.neq) == (18, 14, 2), "Unexpected model layout")
    for pose in ("installation_screenshots", "zero", "walkaround"):
        reset(m, d, pose)
        initial = d.qpos.copy()
        require(d.ncon == 0, pose + " initial collision")
        advance(m, d, 0.5)
        require(np.max(abs(d.qpos - initial)) < 1e-5, pose + " not stationary")
    cameras = ["top_camera", "left_wrist_camera", "right_wrist_camera"]
    initial_cam = [d.camera(c).xpos.copy() for c in cameras]
    worst = 0.0
    for targets in [(80, 0), (0, 80), (20, 45), (60, 10), (40, 40), (0, 0), (80, 80)]:
        for side, width in zip(SIDES, targets):
            set_opening(d, side, width)
        advance(m, d, 0.4)
        for side, width in zip(SIDES, targets):
            worst = max(worst, abs(gap_mm(d, side) - width))
            a, b = [d.joint(f"{side}_finger_{f}_joint").qpos[0] for f in SIDES]
            require(abs(a - b) < 1e-6, "Asymmetric " + side)
            tcp = d.site(side + "_tcp")
            flange = d.body(side + "_Link_06")
            np.testing.assert_allclose(
                tcp.xpos - flange.xpos, flange.xmat.reshape(3, 3)[:, 2] * 0.160, atol=1e-8
            )
        np.testing.assert_allclose(initial_cam, [d.camera(c).xpos for c in cameras], atol=1e-5)
    require(worst < 0.05, "Jaw travel error")
    # Check commanded joint motion and camera parentage on both sides.
    for i, side in enumerate(SIDES):
        reset(m, d)
        actuator = d.actuator("sim_" + side + "_joint_6")
        actuator.ctrl[0] += 0.15
        advance(m, d, 0.7)
        require(abs(d.joint(side + "_joint_6").qpos[0] - actuator.ctrl[0]) < 0.001, "Joint servo")
        for k, c in enumerate(cameras):
            moved = np.linalg.norm(d.camera(c).xpos - initial_cam[k]) > 0.001
            require(moved == (k == i + 1), "Unexpected camera motion: " + c)
    return {
        "mujoco": mj.__version__,
        "arm_axes": 12,
        "sliders": 4,
        "poses": m.nkey,
        "gap_tests": 14,
        "max_gap_error_mm": round(worst, 6),
        "block_drop_during_1s_grip_mm": test_blocks(),
        "both_released": True,
    }
