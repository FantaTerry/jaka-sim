"""Recreate synchronized RGB samples from the unmodified S5 lab model.

Run python -B -m jaka_s5_lab.camera_samples from the workspace or extracted lab.
No real robot interface. Each view is a separately initialized simulation.
"""

from dataclasses import asdict, dataclass
import json
import mujoco as mj
import numpy as np
from . import HERE, load_model, reset

CAMERAS = ("top_camera", "left_wrist_camera", "right_wrist_camera")
OUT = HERE / "preview" / "onboard"


@dataclass(frozen=True)
class Pose:
    key: str
    title: str
    note: str
    base_xy_m_yaw_deg: tuple = (0, 0, 0)
    left_deg: tuple = ()
    right_deg: tuple = ()
    stage: str | None = None


POSES = (
    Pose(
        "table",
        "白台 B",
        "对角放置的 2、3 号 Tag。顶部看台面位置，左右腕从两侧看标记。",
        (-0.215, 0.34, -3),
        (-53.986, 149.562, 47.802, 167.326, 106.339, -87.074),
        (-126.357, 17.717, -47.267, 24.083, -110.063, 86.628),
    ),
    Pose(
        "tags",
        "货架 A · 贴标层",
        "0、1 号 Tag 之间保留空位。两腕向内偏转，同时观察层板前沿。",
        (-0.100082, 0.110913, -91),
        (-58.65, 109.39, 105.41, 153.22, 102.91, -85.62),
        (-121.09, 71.21, -106.28, 27.65, -102.54, 85.97),
    ),
    Pose(
        "cartons",
        "货架 A · 纸箱",
        "原位工件。左腕看封箱胶带，右腕看敞口和前箱壁。",
        (-0.798680, 0.054097, -91),
        (-52.27, 111.99, 108.18, 151.85, 122.39, -82.65),
        (-113.9, 60.66, -103.43, 39.71, -97.33, 88.71),
    ),
    Pose(
        "upper",
        "货架 A · 上层",
        "原位工件。左腕看透明周转箱的盖沿和橙色搭扣，右腕看纸箱手孔。",
        (-0.205324, -0.045274, -91),
        (-95.96, 110.86, 101.26, 160.73, 82.02, -91.32),
        (-97.45, 64.51, -101.10, 26.96, -106.83, 88.74),
    ),
    Pose(
        "rim",
        "近景 · 敞口箱",
        "敞口箱预置在 0、1 号 Tag 之间。双腕从两边观察箱口和内壁。",
        (-0.102874, -0.049062, -91),
        (-65.79, 133.60, 76.74, 170.46, 89.95, -80.91),
        (-112.53, 47.62, -79.38, 11.68, -86.73, 81.69),
        "open",
    ),
    Pose(
        "tote",
        "近景 · 周转箱",
        "周转箱预置在 0、1 号 Tag 之间。双腕从两边观察盖沿伸出量和搭扣。",
        (-0.101932, 0.004929, -91),
        (-64.02, 122.6, 70.56, 199.8, 100.0, -75.9),
        (-121.48, 53.77, -64.7, -25.99, -109.35, 71.61),
        "tote",
    ),
    Pose("home", "对照 · 原始收臂", "场景默认的 lab 姿态。保留腕部随关节转动产生的画面倾斜。"),
)


def set_pose(m, d, pose):
    reset(m, d, stage=pose.stage)
    x, y, yaw = pose.base_xy_m_yaw_deg
    mid = m.body("base_link").mocapid[0]
    a = np.deg2rad(yaw) / 2
    d.mocap_pos[mid] = [x, y, 0]
    d.mocap_quat[mid] = [np.cos(a), 0, 0, np.sin(a)]
    for side, angles in zip(("left", "right"), (pose.left_deg, pose.right_deg)):
        for i, angle in enumerate(np.radians(angles), 1):
            name = f"{side}_joint_{i}"
            lower, upper = m.joint(name).range
            if not lower <= angle <= upper:
                raise ValueError(name)
            d.joint(name).qpos[0] = angle
            d.actuator("sim_" + name).ctrl[0] = angle
    mj.mj_forward(m, d)


def render():
    import cv2
    from PIL import Image

    OUT.mkdir(exist_ok=True, parents=True)
    m = load_model()
    d = mj.MjData(m)
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    )
    w, h = 1280, 720
    report = dict(
        width=w,
        height=h,
        seconds=1,
        model="scene.xml",
        mujoco=mj.__version__,
        opencv=cv2.__version__,
        camera_axes="MuJoCo +X right +Y up -Z forward",
        samples=[],
    )
    robot = m.body("base_link").id
    robot_geom = m.body_rootid[m.geom_bodyid] == robot
    with mj.Renderer(m, height=h, width=w, max_geom=3000) as r:
        for pose in POSES:
            set_pose(m, d, pose)
            initial = d.qpos[:18].copy()
            for _ in range(round(1 / m.opt.timestep)):
                if d.ncon and np.any(robot_geom[d.contact.geom]):
                    raise ValueError("Contact in " + pose.key)
                mj.mj_step(m, d)
            mj.mj_forward(m, d)
            drift = float(np.max(np.abs(initial - d.qpos[:18])))
            if drift > 0.001 or d.warning.number.any() or np.any(robot_geom[d.contact.geom]):
                raise ValueError("Check pose " + pose.key)
            sample = asdict(pose)
            sample.update(
                qpos=d.qpos.tolist(),
                ctrl=d.ctrl.tolist(),
                mocap_pos=d.mocap_pos.tolist(),
                mocap_quat=d.mocap_quat.tolist(),
                max_robot_qpos_change=drift,
                robot_contact=False,
                images={},
            )
            for name in CAMERAS:
                r.update_scene(d, camera=name)
                rgb = r.render()
                file = pose.key + "_" + name + ".png"
                Image.fromarray(rgb).save(OUT / file)
                _, tags, _ = detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
                cam = d.camera(name)
                sample["images"][name] = dict(
                    file=file,
                    detected_ids=[] if tags is None else sorted(tags.ravel().tolist()),
                    fovy_deg=float(m.camera(name).fovy[0]),
                    xyz_m=cam.xpos.tolist(),
                    R_world_camera=cam.xmat.reshape(3, 3).tolist(),
                )
            report["samples"].append(sample)
            print(pose.key, round(drift, 6), [v["detected_ids"] for v in sample["images"].values()])
    (OUT / "poses.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return report


if __name__ == "__main__":
    render()
