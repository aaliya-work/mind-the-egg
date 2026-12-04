"""Phase 5 demo: type a command (or run the 5 demo commands) and watch the robot do it.

  python scripts/run_demo.py                                   all 5 demo commands, one after another, in the viewer
  python scripts/run_demo.py "gently put the egg in the bowl"  just this command
  python scripts/run_demo.py --video                           also save an mp4 per command (camera view)
  python scripts/run_demo.py --no-window                       no viewer (fast), prints results

Each command starts from a fresh table. After the robot finishes, the camera looks again and checks
whether it worked (e.g. "egg inside bowl?"). Results go to outputs/demo/results.json.
"""
import argparse
import json
import os
import re
import signal
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import mujoco
import mujoco.viewer

from scene_graph import load_scene
from skills import run_command

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "demo"
OUT.mkdir(parents=True, exist_ok=True)

DEMO = [
    "gently put the egg in the bowl",
    "firmly push the red block next to the box",
    "slowly place the green block on the orange box",
    "quickly put the blue block next to the sponge",
    "carefully wipe the table with the sponge",
]


# Times New Roman if installed, else Liberation Serif (same letter widths as Times), else DejaVu Serif.
FONT_FILES = [
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/times.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
]


def load_font(size):
    for f in FONT_FILES:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def wrap(draw, text, font, max_w):
    lines, line = [], ""
    for word in text.split():
        test = f"{line} {word}".strip()
        if draw.textlength(test, font=font) <= max_w:
            line = test
        else:
            lines.append(line)
            line = word
    return lines + [line] if line else lines


class Video:
    """Saves what front_cam sees, with the whole prompt written on top (and which step is running)."""

    def __init__(self, path, model, caption, size=(960, 540)):
        self.w, self.h = size
        self.model = model
        self.renderer = None                       # made on first use (each one is a separate GPU context)
        self.out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (self.w, self.h))
        self.caption = caption                     # the full prompt
        self.step = ""                             # e.g. "step 2 of 3: put it in the bowl"
        self.path = path
        self.speed_note = ""
        self.font = load_font(18)
        self.font_small = load_font(14)
        self._overlay_key, self._overlay = None, None

    def render(self, model, data):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(model, height=self.h, width=self.w)
        self.renderer.update_scene(data, camera="front_cam")
        return cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)

    def _make_overlay(self):
        """Text panel as an RGBA image; rebuilt only when the text changes."""
        panel = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        d = ImageDraw.Draw(panel)
        pad, y = 14, 12
        if self.caption:
            lines = wrap(d, f"\u201c{self.caption}\u201d", self.font, self.w - 2 * pad - 20)
            if self.step:
                lines_small = wrap(d, self.step, self.font_small, self.w - 2 * pad - 20)
            else:
                lines_small = []
            h = len(lines) * 23 + len(lines_small) * 18 + (6 if lines_small else 0) + 12
            d.rounded_rectangle([pad - 6, y - 6, self.w - pad + 6, y + h - 6], radius=8, fill=(0, 0, 0, 120))
            for ln in lines:
                d.text((pad + 4, y), ln, font=self.font, fill=(255, 255, 255, 255))
                y += 23
            y += 6
            for ln in lines_small:
                d.text((pad + 4, y), ln, font=self.font_small, fill=(215, 215, 215, 255))
                y += 18
        if self.speed_note:
            tw = d.textlength(self.speed_note, font=self.font_small)
            d.rounded_rectangle([self.w - tw - 24, self.h - 32, self.w - 10, self.h - 10], radius=6, fill=(0, 0, 0, 120))
            d.text((self.w - tw - 17, self.h - 30), self.speed_note, font=self.font_small, fill=(255, 255, 255, 255))
        return np.array(panel)

    def write(self, img):
        key = (self.caption, self.step, self.speed_note)
        if key != self._overlay_key:
            self._overlay_key, self._overlay = key, self._make_overlay()
        a = self._overlay[..., 3:4].astype(np.float32) / 255
        text_bgr = self._overlay[..., 2::-1].astype(np.float32)
        out = (img.astype(np.float32) * (1 - a) + text_bgr * a).astype(np.uint8)
        self.out.write(out)

    def frame(self, model, data):
        self.write(self.render(model, data))

    def close(self):
        self.out.release()
        if self.renderer is not None:
            self.renderer.close()


def run(text, show, save_video):
    model, data = load_scene()
    video = Video(OUT / (re.sub(r"[^a-z]+", "_", text.lower()).strip("_") + ".mp4"), model, text) if save_video else None
    try:
        if show:
            with mujoco.viewer.launch_passive(model, data) as viewer:
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
                model.vis.map.force = 0.005
                model.vis.scale.forcewidth = 0.01   # thin force arrows (default 0.1 is very wide)
                result = run_command(text, viewer=viewer, video=video, model=model, data=data)
        else:
            result = run_command(text, video=video, model=model, data=data)
    except KeyboardInterrupt:
        result = {"command": text, "ok": False, "message": "window closed"}
    if video:
        video.close()
    return result


def quit_now(*_):
    """Ctrl+C: leave immediately. Normal Python shutdown tries to tidy up the 3D windows and can crash or hang."""
    print("\nbye (videos of finished commands are saved)")
    os._exit(0)


signal.signal(signal.SIGINT, quit_now)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("commands", nargs="*", help="commands to run (default: the 5 demo commands)")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    results = []
    for text in args.commands or DEMO:
        print(f'\n>>> "{text}"')
        r = run(text, show=not args.no_window, save_video=args.video)
        results.append(r)
        if r.get("note"):
            print("   ", r["note"])
        print(f"    {'OK ' if r['ok'] else 'FAILED'}  {r['message']}")
        if r.get("check"):
            print(f"    camera check: {r['check']}")
        if "settings" in r:
            s = r["settings"]
            print(f"    settings: force {s['force']:.0f} N, grip {s['grip']:.0f} N, approach {1000 * s['approach_speed']:.0f} mm/s, "
                  f"move {100 * s['move_speed']:.0f} cm/s | took {r['time_s']} s | egg peak {r['egg_peak_N']} N"
                  + (" BROKEN" if r.get("egg_broken") else ""))
    json.dump(results, open(OUT / "results.json", "w"), indent=2, default=str)
    print(f"\n{sum(r['ok'] for r in results)}/{len(results)} commands worked. Saved {OUT / 'results.json'}")
    import os
    os._exit(0)   # skip graphics cleanup, which can crash on exit
