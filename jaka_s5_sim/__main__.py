"""Run the offline viewer, headless check or preview exporter."""

import argparse
import json
from queue import SimpleQueue
from time import perf_counter, sleep

import mujoco as mj

from . import SIDES, gap_mm, load_model, reset, set_opening

VIEWS = (
    None,
    "shoulders",
    "left_detail",
    "right_detail",
    "top_camera",
    "left_wrist_camera",
    "right_wrist_camera",
    "front",
    "side",
    "rear",
)


def view(args):
    import mujoco.viewer

    m = load_model()
    d = mj.MjData(m)
    targets = {}

    def initial():
        targets.clear()
        reset(m, d, args.pose)
        if args.gap is not None:
            for side, width in zip(SIDES, args.gap):
                for f in SIDES:
                    d.joint(f"{side}_finger_{f}_joint").qpos[0] = width * 0.0005
                set_opening(d, side, width)
            mj.mj_forward(m, d)

    initial()
    events = SimpleQueue()
    index = 0
    print("Enter: cycle cameras    Home: free view    Up: reset    Left / Right: toggle jaws")
    with mujoco.viewer.launch_passive(
        m, d, key_callback=events.put, show_left_ui=False, show_right_ui=False
    ) as viewer:

        def camera():
            with viewer.lock():
                if index:
                    viewer.cam.type = mj.mjtCamera.mjCAMERA_FIXED
                    viewer.cam.fixedcamid = m.camera(VIEWS[index]).id
                else:
                    viewer.cam.type = mj.mjtCamera.mjCAMERA_FREE
                    viewer.cam.lookat[:] = [0.06, 0, 0.845]
                    viewer.cam.distance = 3.05
                    viewer.cam.azimuth = 212
                    viewer.cam.elevation = -16

        camera()
        last = perf_counter()
        while viewer.is_running():
            now = perf_counter()
            while not events.empty():
                key = events.get()
                if key in (257, 268):  # GLFW Enter, Home
                    index = (index + 1) % len(VIEWS) if key == 257 else 0
                    camera()
                elif key == 265:  # Up
                    initial()
                elif key in (263, 262):  # Left, Right
                    side = SIDES[int(key == 262)]
                    width = targets.get(side, d.actuator(side + "_opening").ctrl[0] * 1000)
                    targets[side] = 0 if width > 40 else 80
            # A slow render should not cause unbounded physics catch-up.
            steps = min(25, int((now - last) / m.opt.timestep))
            if steps:
                for _ in range(steps):
                    # Slew only keyboard commands. Leave the control sliders usable.
                    for side, target in list(targets.items()):
                        width = d.actuator(side + "_opening").ctrl[0] * 1000
                        limit = 80 * m.opt.timestep
                        if abs(target - width) <= limit:
                            set_opening(d, side, targets.pop(side))
                        else:
                            set_opening(d, side, width + (limit if width < target else -limit))
                    mj.mj_step(m, d)
                last = now if steps == 25 else last + steps * m.opt.timestep
            viewer.set_texts(
                (
                    mj.mjtFont.mjFONT_NORMAL,
                    mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                    "JAKA S5  /  "
                    + (VIEWS[index] or "free view")
                    + f"     L {gap_mm(d,'left'):.1f} mm    R {gap_mm(d,'right'):.1f} mm\n"
                    "Left / Right   jaws     Enter   camera     Home   orbit     Up   reset",
                    "",
                )
            )
            viewer.sync()
            sleep(max(0, 1 / 60 - (perf_counter() - now)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="run headless numerical tests")
    modes.add_argument("--preview", action="store_true", help="render PNGs in preview/")
    modes.add_argument("--movie", action="store_true", help="render preview MP4 and PNGs")
    parser.add_argument("--gap", nargs=2, type=float, metavar=("LEFT_MM", "RIGHT_MM"))
    parser.add_argument(
        "--pose", choices=("walkaround", "zero", "installation_screenshots"), default="walkaround"
    )
    args = parser.parse_args()
    if args.gap and not all(0 <= x <= 80 for x in args.gap):
        parser.error("each opening must be between 0 and 80 mm")
    if args.check:
        from .check import run

        print(json.dumps(run(), indent=2))
    elif args.preview or args.movie:
        from .preview import render

        render(args.movie)
    else:
        view(args)


if __name__ == "__main__":
    main()
