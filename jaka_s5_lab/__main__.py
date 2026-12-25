"""JAKA S5 workcell. The viewer starts with the four task items on their shelves."""

import argparse
import json
from queue import SimpleQueue
from time import perf_counter, sleep
import mujoco as mj
from jaka_s5_sim import SIDES, gap_mm, set_opening
from . import load_model, reset, ITEMS

VIEWS = (
    "free",
    "overview",
    "workpieces",
    "tags_A",
    "tags_B",
    "aisle",
    "plan",
    "video_00",
    "video_21",
    "video_39",
    "video_41",
    "top_camera",
    "left_wrist_camera",
    "right_wrist_camera",
)


def view(args):
    import mujoco.viewer

    m = load_model()
    d = mj.MjData(m)
    stage = args.stage
    targets = {}

    def init():
        targets.clear()
        reset(m, d, stage, args.station)

    init()
    index = VIEWS.index(args.view)
    events = SimpleQueue()
    print("Enter: views   Home: orbit   Up: reset   Left/Right: jaws   Down: cycle items")
    with mujoco.viewer.launch_passive(
        m, d, key_callback=events.put, show_left_ui=False, show_right_ui=False
    ) as v:

        def camera():
            with v.lock():
                if index:
                    v.cam.type = mj.mjtCamera.mjCAMERA_FIXED
                    v.cam.fixedcamid = m.camera(VIEWS[index]).id
                else:
                    v.cam.type = mj.mjtCamera.mjCAMERA_FREE
                    v.cam.lookat[:] = (0.34, -0.475, 0.757)
                    v.cam.distance = 4.8
                    v.cam.azimuth = 235
                    v.cam.elevation = -22

        camera()
        start = perf_counter()
        while v.is_running():
            now = perf_counter()
            while not events.empty():
                key = events.get()
                if key in (257, 268):
                    index = (index + 1) % len(VIEWS) if key == 257 else 0
                    camera()
                elif key == 265:
                    init()
                elif key == 264:  # Down
                    layouts = (None, *ITEMS)
                    stage = layouts[(layouts.index(stage) + 1) % len(layouts)]
                    init()
                elif key in (263, 262):
                    side = SIDES[int(key == 262)]
                    width = targets.get(side, d.actuator(side + "_opening").ctrl[0] * 1000)
                    targets[side] = 0 if width > 40 else 80
            steps = min(25, int((now - start) / m.opt.timestep))
            for _ in range(steps):
                for side, target in list(targets.items()):
                    width = d.actuator(side + "_opening").ctrl[0] * 1000
                    limit = 80 * m.opt.timestep
                    if abs(target - width) <= limit:
                        set_opening(d, side, targets.pop(side))
                    else:
                        set_opening(d, side, width + (limit if width < target else -limit))
                mj.mj_step(m, d)
            start = now if steps == 25 else start + steps * m.opt.timestep
            v.set_texts(
                (
                    mj.mjtFont.mjFONT_NORMAL,
                    mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                    f"JAKA S5    /    {VIEWS[index]}    /    {(args.station+' + '+stage) if stage else 'stock'}     "
                    f"L {gap_mm(d,'left'):.1f} mm   R {gap_mm(d,'right'):.1f} mm\n"
                    "Enter  view    Home  orbit    Down  item    Up  reset    Left / Right  jaws",
                    "",
                )
            )
            v.sync()
            sleep(max(0, 1 / 60 - (perf_counter() - now)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="check stock and all A/B placements without a display"
    )
    mode.add_argument(
        "--check-tags",
        action="store_true",
        help="decode IDs and compare corner projections (OpenCV)",
    )
    mode.add_argument(
        "--preview", action="store_true", help="render the default placement to preview/ (Pillow)"
    )
    p.add_argument("--stage", choices=ITEMS, help="relocate this single item on reset")
    p.add_argument(
        "--station", choices=("A", "B"), default="A", help="place staged item on shelf A or table B"
    )
    p.add_argument("--view", choices=VIEWS, default="free")
    args = p.parse_args()
    if args.check:
        from .check import run

        print(json.dumps(run(), indent=2))
    elif args.check_tags:
        from .vision import check

        print(json.dumps(check(), indent=2))
    elif args.preview:
        from .preview import render

        render()
    else:
        view(args)


if __name__ == "__main__":
    main()
