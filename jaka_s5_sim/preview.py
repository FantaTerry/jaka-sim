"""Reproduce the inspection stills and short film, using MuJoCo offscreen rendering."""

from pathlib import Path
from math import cos, pi

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import load_model, reset, set_opening, gap_mm
from .check import blocks

OUT = Path(__file__).resolve().parent / "preview"
FPS = 25


def orbit(angle, elevation=-16, distance=3.08):
    cam = mj.MjvCamera()
    cam.lookat[:] = (0.06, 0, 0.84)
    cam.distance = distance
    cam.azimuth = angle
    cam.elevation = elevation
    return cam


def still(renderer, data, cam):
    renderer.update_scene(data, camera=cam)
    return Image.fromarray(renderer.render())


def label(image, caption, english, x=24):
    try:
        font = ImageFont.truetype("msyhbd.ttc", 21)
    except OSError:
        font = ImageFont.load_default()
        caption = english
    draw = ImageDraw.Draw(image)
    width = draw.textlength(caption, font)
    draw.rounded_rectangle((x, 23, x + width + 36, 69), radius=6, fill=(29, 39, 52))
    draw.rectangle((x + 1, 28, x + 5, 64), fill=(201, 68, 68))
    draw.text((x + 20, 45), caption, font=font, anchor="lm", fill=(247, 249, 252))


def render(movie=False):
    OUT.mkdir(exist_ok=True)
    m = load_model()
    d = mj.MjData(m)
    reset(m, d)
    with mj.Renderer(m, height=960, width=960) as r:
        pair = Image.new("RGB", (1926, 960), "white")
        pair.paste(still(r, d, orbit(199)), (0, 0))
        pair.paste(still(r, d, "right_detail"), (966, 0))
        pair.save(OUT / "overview.png")
    with mj.Renderer(m, height=720, width=1280) as r:
        for cam in ("top_camera", "left_wrist_camera", "right_wrist_camera", "shoulders"):
            still(r, d, cam).save(OUT / (cam + ".png"))
        if movie:
            from imageio_ffmpeg import write_frames

            writer = write_frames(
                str(OUT / "tour.mp4"),
                (1280, 720),
                fps=FPS,
                quality=8,
                macro_block_size=1,
                output_params=["-movflags", "+faststart"],
            )
            writer.send(None)
            try:
                for image in frames(m, d, r):
                    writer.send(image.tobytes())
            finally:
                writer.close()


def frames(m, d, r):
    for n in range(5 * FPS):
        t = n / (5 * FPS - 1)
        view = orbit(179 - 53 * cos(pi * t), -16 - 7 * np.sin(pi * t))
        image = still(r, d, view)
        label(image, "节卡 S5   /   实拍参考姿态", "JAKA S5   /   Estimated pose")
        yield image
    # Command full gap inputs. The fingers move only through actuators.
    for n in range(4 * FPS):
        target = 40 + 40 * cos(2 * pi * n / (4 * FPS - 1))
        set_opening(d, "right", target)
        mj.mj_step(m, d, nstep=round(1 / FPS / m.opt.timestep))
        mj.mj_forward(m, d)
        image = still(r, d, "right_detail")
        gap = gap_mm(d, "right")
        label(image, f"右夹爪   /   指间距 {gap:04.1f} mm", f"PGI    {gap:04.1f} mm")
        yield image
    # Slow motion of the final 250 ms, without attaching the block to the jaw.
    test, state = blocks()
    with mj.Renderer(test, height=720, width=1280) as close:
        for n in range(3 * FPS):
            released = n >= FPS
            if n == FPS:
                for side in ("left", "right"):
                    set_opening(state, side, 80)
            steps = 20 if not released else (2 + n % 2)
            mj.mj_step(test, state, nstep=steps)
            mj.mj_forward(test, state)
            image = still(close, state, "right_detail")
            if released:
                label(image, "松开试块   /   8 倍慢放", "Release   /   8x slower")
            else:
                label(image, "接触测试   /   54 mm 自由试块", "Contact   /   54 mm free block")
            yield image
