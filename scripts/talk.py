"""Talk to the robot: type commands one after another; the table keeps its state between commands.

  python scripts/talk.py                 viewer + prompt, word rules first, local LLM (ollama) if the rules get stuck
  python scripts/talk.py --parser ollama always use the LLM to read commands
  python scripts/talk.py --parser rules  never use the LLM
  python scripts/talk.py --no-video      don't record
  python scripts/talk.py --speed 4       viewer and videos at 4x real time (default 2x; 1 = real time)

Every prompt you type is recorded to outputs/session_<time>/NN_<prompt>.mp4 (all its steps in one video),
and the whole session to outputs/session_<time>/full_session.mp4 (camera view, current step written on top).
Type:  reset  (fresh table)   scene  (what the camera sees now)   quit
"""
import argparse
import json
import os
import re
import signal
import sys
import termios
import readline  # noqa: F401  (arrow keys and history at the prompt)
import time
import traceback
from pathlib import Path

import mujoco
import mujoco.viewer

from run_demo import Video
from scene_graph import load_scene, perceive
from adverbs import split_steps
from skills import run_command

ROOT = Path(__file__).resolve().parent.parent


def describe_scene(model, data):
    calib = json.load(open(ROOT / "outputs" / "calib" / "camera_calibration.json"))
    with mujoco.Renderer(model, height=calib["height"], width=calib["width"]) as r:
        graph, _, _ = perceive(model, data, r, calib)
    for rel in graph["relations"]:
        if rel["relation"] != "near":
            print(f"    {rel['subject']} {rel['relation']} {rel['object']}")


OPEN_VIDEOS = []          # closed properly on any exit, so the mp4 files are playable

# Remember how the terminal is set up now. The quick exit (os._exit) skips the step that puts the
# terminal back to normal after typing at the prompt, which left it needing "reset". We do it ourselves.
try:
    TERMINAL = termios.tcgetattr(sys.stdin.fileno())
except Exception:
    TERMINAL = None


def restore_terminal():
    if TERMINAL is not None:
        try:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, TERMINAL)
        except Exception:
            pass


class Both:
    """Send every frame to several videos (this prompt's video + the whole-session video)."""

    def __init__(self, *videos):
        self.videos = [v for v in videos if v is not None]

    def frame(self, model, data):
        img = self.videos[0].render(model, data)       # render once, write to all
        for v in self.videos:
            v.write(img)


def close_videos():
    for v in OPEN_VIDEOS:
        try:
            v.close()
        except Exception:
            pass
    OPEN_VIDEOS.clear()


def quit_now(*_):
    """Ctrl+C: save the videos, then leave immediately (normal shutdown of the 3D window can crash or hang)."""
    close_videos()
    restore_terminal()
    print("\nbye (videos saved)", flush=True)
    os._exit(0)


signal.signal(signal.SIGINT, quit_now)


def leave(out):
    """Quit from inside the viewer block: closing the 3D window the normal way can hang the terminal."""
    close_videos()
    restore_terminal()
    print(f"\nVideos in {out}", flush=True)
    os._exit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parser", default="auto", choices=["auto", "rules", "ollama"])
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--speed", type=float, default=2.0, help="viewer and videos run this many times faster than real time")
    args = ap.parse_args()

    out = ROOT / "outputs" / time.strftime("session_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    model, data = load_scene()
    n = 0
    session_video = None
    if not args.no_video:
        session_video = Video(out / "full_session.mp4", model, "")
        OPEN_VIDEOS.append(session_video)
    print(__doc__.split("\n\n")[-1].strip())
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
        model.vis.map.force = 0.005
        model.vis.scale.forcewidth = 0.01   # thin force arrows (default 0.1 is very wide)
        print("\nOn the table now:")
        describe_scene(model, data)
        while viewer.is_running():
            try:
                text = input("\nsay> ").strip()
            except EOFError:
                leave(out)
            if not text:
                continue
            if text in ("quit", "exit", "q"):
                leave(out)
            if text == "reset":
                _, fresh_d = load_scene()
                with viewer.lock():
                    mujoco.mj_resetData(model, data)
                    data.qpos[:] = fresh_d.qpos
                    data.ctrl[:] = fresh_d.ctrl
                    mujoco.mj_forward(model, data)
                viewer.sync()
                print("    fresh table")
                continue
            if text == "scene":
                describe_scene(model, data)
                continue

            steps = split_steps(text)
            if len(steps) > 1:
                print(f"    {len(steps)} steps: " + " | ".join(steps))
            n += 1
            prompt_video = None
            if not args.no_video:                      # one video for the whole prompt, all its steps
                name = re.sub(r"[^a-z]+", "_", text.lower()).strip("_")[:60]
                prompt_video = Video(out / f"{n:02d}_{name}.mp4", model, text)
                OPEN_VIDEOS.append(prompt_video)
            last_object = None
            for i, step in enumerate(steps, 1):
                for v in (prompt_video, session_video):
                    if v is not None:
                        v.caption = text                                   # the whole prompt, as typed
                        v.step = f"step {i} of {len(steps)}: {step}" if len(steps) > 1 else ""
                        v.speed_note = f"{args.speed:g}x speed" if args.speed != 1 else ""
                video = Both(prompt_video, session_video) if not args.no_video else None
                try:
                    r = run_command(step, viewer=viewer, video=video, model=model, data=data, parser=args.parser,
                                    speed=args.speed, previous_object=last_object)
                    last_object = r.get("object") or last_object
                except KeyboardInterrupt:
                    quit_now()
                except Exception:                      # show the error, keep the session alive
                    traceback.print_exc()
                    r = {"ok": False, "message": "error (see above)"}
                if len(steps) > 1:
                    print(f"  > {step}")
                print(f"    understood: {r.get('action')} {r.get('object')} {r.get('relation') or ''} {r.get('target') or ''} "
                      f"| adverbs {r.get('adverbs')} | read by {r.get('parser')}")
                if r.get("note"):
                    print("   ", r["note"])
                print(f"    {'OK ' if r['ok'] else 'FAILED'}  {r['message']}")
                if r.get("check"):
                    print(f"    camera check: {r['check']}")
                if "settings" in r:
                    s = r["settings"]
                    print(f"    force {s['force']:.0f} N, grip {s['grip']:.0f} N, approach {1000 * s['approach_speed']:.0f} mm/s, "
                          f"move {100 * s['move_speed']:.0f} cm/s | {r['time_s']} s | egg peak {r['egg_peak_N']} N"
                          + (" BROKEN" if r.get("egg_broken") else ""))
                if not r["ok"]:
                    if len(steps) > 1:
                        print("    stopping here: a step failed")
                    break
            if prompt_video is not None:
                prompt_video.close()
                OPEN_VIDEOS.remove(prompt_video)
                print(f"    video: {prompt_video.path}")
        leave(out)                   # viewer window was closed


if __name__ == "__main__":
    main()
