"""Export MuJoCo stills with a portrait strip matching three phone viewpoints."""

from PIL import Image, ImageDraw, ImageFont
import mujoco as mj
from . import HERE, load_model, reset

OUT = HERE / "preview"


def render():
    OUT.mkdir(exist_ok=True)
    m = load_model()
    d = mj.MjData(m)
    reset(m, d)

    def shot(renderer, cam):
        renderer.update_scene(d, camera=cam)
        return Image.fromarray(renderer.render())

    with mj.Renderer(m, height=1080, width=1728, max_geom=3000) as r:
        for cam in ("overview", "plan", "workpieces", "aisle"):
            shot(r, cam).save(OUT / (cam + ".png"))
        tags = Image.new("RGB", (2168, 675), "#eff2f4")
        for i, name in enumerate(("tags_A", "tags_B")):
            tags.paste(shot(r, name).resize((1080, 675), Image.Resampling.LANCZOS), (1088 * i, 0))
        tags.save(OUT / "tags.png")
    with mj.Renderer(m, height=1280, width=720, max_geom=3000) as r:
        out = Image.new("RGB", (2176, 1356), "#172638")
        labels = ImageDraw.Draw(out)
        try:
            font = ImageFont.truetype("msyhbd.ttc", 31)
            titles = (
                "00.0 s    白色工作台  /  B",
                "21.5 s    货架与工件  /  A",
                "41.6 s    机器人与工位",
            )
        except OSError:
            font = ImageFont.load_default()
            titles = ("00.0 s   Table B", "21.5 s   Rack A", "41.6 s   JAKA S5")
        for i, cam in enumerate(("video_00", "video_21", "video_41")):
            x = i * 728
            out.paste(shot(r, cam), (x, 76))
            labels.text((x + 24, 16), titles[i], fill="white", font=font)
        out.save(OUT / "views.png")


if __name__ == "__main__":
    render()
