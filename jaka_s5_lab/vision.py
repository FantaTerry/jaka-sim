"""Optional OpenCV check of printed IDs, rotation and sampled video views."""

import json
import numpy as np
import mujoco as mj
from . import load_model, reset, HERE, survey


def corners(m, d, cam, tag, edge, width, height):
    f = 0.5 * height / np.tan(np.radians(m.camera(cam).fovy[0]) / 2)
    half = edge / 2
    offsets = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
    s = d.site(f"tag_{tag}")
    pts = s.xpos + offsets @ s.xmat.reshape(3, 3).T
    c = d.camera(cam)
    x, y, z = ((pts - c.xpos) @ c.xmat.reshape(3, 3)).T
    return np.column_stack((width / 2 - f * x / z, height / 2 + f * y / z))


def rms(a, b):
    return round(float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1)))), 2)


def check():
    import cv2

    m = load_model()
    d = mj.MjData(m)
    reset(m, d)
    cfg = json.loads((HERE / "layout.json").read_text(encoding="utf8"))
    edge = cfg["tag_size"]
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    detector = cv2.aruco.ArucoDetector(dictionary)
    render_errors = {}
    w, h = 1440, 900
    with mj.Renderer(m, height=h, width=w, max_geom=3000) as r:
        for camera, expected in [("tags_A", {0, 1}), ("tags_B", {2, 3})]:
            r.update_scene(d, camera=camera)
            gray = cv2.cvtColor(r.render(), cv2.COLOR_RGB2GRAY)
            polys, ids, _ = detector.detectMarkers(gray)
            if ids is None or sorted(ids.ravel()) != sorted(expected):
                raise ValueError(f"{camera}: expected {expected}, detected {ids}")
            for i, poly in zip(ids.ravel(), polys):
                err = rms(corners(m, d, camera, i, edge, w, h), poly[0])
                if err > 3:
                    raise ValueError(
                        f"{camera}: wrong corner order or position for ID {i} ({err} px)"
                    )
                render_errors[str(i)] = err

    # Regression against the video samples, retaining detector corner order.
    # These are points used in the fit, not an independent calibration.
    views = {}
    for name, ids, samples in [
        ("video_00", [2, 3], survey.B0),
        ("video_21", [0, 1], survey.A21),
        ("video_39", [2, 3], survey.B39),
        ("video_41", [2, 3], survey.B41),
    ]:
        pred = np.vstack([corners(m, d, name, i, edge, 720, 1280) for i in ids])
        views[name] = rms(pred, np.array(samples))
    return {
        "family": "tag36h11",
        "decoded_corner_rms_px": dict(sorted(render_errors.items())),
        "in_sample_reprojection_rms_px": views,
    }
