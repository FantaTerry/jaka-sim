"""Headless checks for stock placement, open collision features and shelf support."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import load_model, reset


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _features(m, item):
    """Probe the local collision boxes, ignoring zero-mass decals and sites."""
    name, kind = item["name"], item["kind"]
    w, d, h = item["size"]
    active = (m.geom_bodyid == m.body(name).id) & (m.geom_contype != 0)
    low = (m.geom_pos - m.geom_size)[active]
    high = (m.geom_pos + m.geom_size)[active]
    np.testing.assert_allclose(low.min(axis=0), [-w / 2, -d / 2, 0], atol=1e-7)
    np.testing.assert_allclose(high.max(axis=0), [w / 2, d / 2, h], atol=1e-7)

    def solid(*point):
        return np.any(np.all((low <= point) & (point <= high), axis=1))

    if kind == "slot":
        _, y, z = m.site(name + "_hole").pos
        top = m.site(name + "_hole_top").pos[2]
        _check(solid(0, y, top + 0.001), name + ": missing upper edge")
        _check(not solid(0, y, z) and not solid(0, 0, z), name + ": blocked handle")
    elif kind == "open":
        _check(solid(0, -d / 2 + 0.002, h - 0.005), name + ": missing front edge")
        _check(
            not any(
                (lo[0] <= 0 <= hi[0] and lo[1] <= 0 <= hi[1] and hi[2] > 0.005)
                for lo, hi in zip(low, high)
            ),
            name + ": blocked interior",
        )
    elif kind == "tote":
        for side in ("left", "right"):
            x, y, z = m.site(name + "_lip_" + side).pos
            _check(solid(x, y, z + 0.002) and not solid(x, y, z - 0.01), name + ": blocked lip")
    elif kind == "sealed":
        _check(solid(0, 0, h / 2), name + ": missing carton")


def run():
    cfg = json.loads(Path(__file__).with_name("layout.json").read_text(encoding="utf-8"))
    rack = cfg["rack"]
    items = {i["name"]: i for i in cfg["items"]}
    m = load_model()
    d = mj.MjData(m)
    free = {m.joint(i).name for i, t in enumerate(m.jnt_type) if t == mj.mjtJoint.mjJNT_FREE}
    _check(len(items) == 4 and free == {n + "_free" for n in items}, "Unexpected free joints")
    for item in items.values():
        _features(m, item)

    results = {}
    ids = [m.body(n).id for n in items]
    cases = [("A", None)] + [(st, n) for st in ("A", "B") for n in items]
    for station, stage in cases:
        reset(m, d, stage=stage, station=station)
        mj.mj_forward(m, d)
        start = d.xpos[ids].copy()
        start_rot = d.xmat[ids].copy()
        axes = d.body("rack").xmat.reshape(3, 3)
        expected = {}
        for bid, (name, item) in zip(ids, items.items()):
            if station == "B" and stage == name:
                np.testing.assert_allclose(d.xmat[bid], d.body("station_B").xmat, atol=1e-6)
                np.testing.assert_allclose(d.xpos[bid], d.site("B_center").xpos, atol=0.001)
                expected[bid] = m.geom("board_top").id
                continue
            np.testing.assert_allclose(d.xmat[bid], axes.ravel(), atol=1e-6)
            level = rack["station_level"] if stage == name else item["level"]
            xy = rack["stage_xy"] if stage == name else item["xy"]
            position = d.body("rack").xpos + axes @ [*xy, rack["levels"][level]]
            np.testing.assert_allclose(d.xpos[bid], position, atol=0.001)
            expected[bid] = m.geom(f"task_deck_{level}").id

        def contacts():
            supported = set()
            for c in d.contact:
                a, b = c.geom1, c.geom2
                if m.geom_bodyid[b] in expected:
                    a, b = b, a
                bid = m.geom_bodyid[a]
                if expected.get(bid) != b:
                    raise ValueError(
                        f"{stage}: {m.body(bid).name}/{m.geom(a).name} "
                        f"contacts {m.body(m.geom_bodyid[b]).name}/{m.geom(b).name}"
                    )
                supported.add(bid)
            return supported

        contacts()
        for _ in range(round(1 / m.opt.timestep)):
            mj.mj_step(m, d)
            contacts()
        mj.mj_forward(m, d)
        _check(contacts() == set(ids), f"{stage}: missing support")
        shift = np.linalg.norm(d.xpos[ids] - start, axis=1).max()
        _check(abs(d.xmat[ids] - start_rot).max() < 0.001, f"{stage}: rotated")
        speed = max(abs(d.joint(n + "_free").qvel).max() for n in items)
        _check(shift < 0.002 and speed < 0.001 and not d.warning.number.any(), f"{stage}: unstable")
        results[f"{station}_{stage}" if stage else "stock"] = {
            "max_shift_mm": round(float(shift * 1000), 4),
            "supported_items": len(ids),
        }
    return {"free_items": list(items), "settle_s": 1, "placements": results}
