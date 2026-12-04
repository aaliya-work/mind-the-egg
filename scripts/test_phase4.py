"""Phase 4 test: words -> settings, and "the egg breaks if you push too hard".

  python scripts/test_phase4.py              parse some commands, then press on the egg in the viewer
  python scripts/test_phase4.py --plots      same, no window; saves outputs/phase4/egg_press.png
  python scripts/test_phase4.py --ollama     use a local LLM (ollama) instead of word rules for parsing

Part A: typed commands -> instruction + settings (printed).
Part B: the hand presses down on the egg three times: "gently", normal, "firmly".
        The egg turns yellow (broken) if the force goes over 30 N.
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from adverbs import parse_command, settings_for
from gripper import CLOSED_PRESS
from egg import BREAK_FORCE, Egg
from impedance import CartesianImpedance
from scene_graph import load_scene, perceive

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "phase4"
OUT.mkdir(parents=True, exist_ok=True)

COMMANDS = [
    "gently put the egg in the bowl",
    "firmly push the red block next to the box",
    "quickly pick up the blue block",
    "carefully wipe the table with the sponge",
    "slowly place the green block on the orange box",
    "put the banana on the box",
]


def smooth(a):
    a = np.clip(a, 0, 1)
    return a * a * (3 - 2 * a)


def press_on(model, data, ctrl, R_down, egg, xy, settings, on_step=None):
    """Move above xy, come down slowly until touching, push with settings['force'], lift. Returns a log."""
    ctrl.set_stiffness(settings["stiffness"])
    dt = model.opt.timestep
    p0, _ = ctrl.hand_pose(data)
    above = np.array([*xy, 0.10])
    T_move = max(1.0, np.linalg.norm(above - p0) / settings["move_speed"])
    log = {"t": [], "force": []}
    s = {"phase": "move", "t0": data.time}
    last = p0.copy()

    while True:
        t = data.time - s["t0"]
        f = egg.update(data)
        hand, _ = ctrl.hand_pose(data)
        if s["phase"] == "move":                                   # 1. go above the egg
            target = p0 + smooth(t / T_move) * (above - p0)
            if t > T_move + 0.5:
                s.update(phase="approach", t0=data.time)
        elif s["phase"] == "approach":                             # 2. come down slowly until touching
            target = above - np.array([0, 0, settings["approach_speed"] * t])
            if f > settings["touch_force"]:
                s.update(phase="push", t0=data.time, z_touch=hand[2], start=last.copy())
            elif t > 30:
                break
        elif s["phase"] == "push":                                 # 3. target 2 cm past the touch point, hold
            down = np.array([*xy, s["z_touch"] - settings["force"] / settings["stiffness"]])
            target = s["start"] + smooth(t / 1.0) * (down - s["start"])
            if t > 3.0:
                s.update(phase="lift", t0=data.time, start=target.copy())
        else:                                                      # 4. lift off
            target = s["start"] + smooth(t / 1.5) * (above - s["start"])
            if t > 1.5:
                break
        v = None if f > settings["touch_force"] else (target - last) / dt
        last = target.copy()
        data.ctrl[:7] = ctrl.compute(data, target, R_down, v)
        mujoco.mj_step(model, data)
        log["t"].append(data.time)
        log["force"].append(f)
        if on_step is not None and not on_step(target):
            return None
    return {k: np.array(v) for k, v in log.items()}


def part_a(graph, backend):
    print("=== Part A: commands -> instructions ===")
    for text in COMMANDS:
        cmd = parse_command(text, graph, backend)
        st = cmd["settings"]
        print(f'\n"{text}"')
        print(f"  action={cmd['action']}  object={cmd['object']}  target={cmd['target']}  "
              f"relation={cmd['relation']}  adverbs={cmd['adverbs']}")
        print(f"  settings: force {st['force']:.0f} N, stiffness {st['stiffness']:.0f} N/m, "
              f"approach {1000 * st['approach_speed']:.0f} mm/s, move {100 * st['move_speed']:.0f} cm/s")
        if cmd["problems"]:
            print("  PROBLEM:", "; ".join(cmd["problems"]), "-> robot would ask instead of moving")


def part_b(show):
    print(f"\n=== Part B: pressing on the egg (breaks above {BREAK_FORCE:.0f} N) ===")
    model, data = load_scene()
    ctrl = CartesianImpedance(model, q_posture=data.qpos[:7].copy())
    _, R_down = ctrl.hand_pose(data)
    data.ctrl[7] = CLOSED_PRESS                                               # fingers closed: press with the fingertips
    egg = Egg(model)
    egg_xy = data.body("egg").xpos[:2].copy()
    trials = [("gently", ["gently"]), ("normal", []), ("firmly", ["firmly"])]
    results = []

    viewer = mujoco.viewer.launch_passive(model, data) if show else None
    clock = {"wall": time.time(), "sim": data.time}

    def on_step(target):
        if not viewer.is_running():
            return False
        with viewer.lock():
            viewer.user_scn.ngeom = 1
            mujoco.mjv_initGeom(viewer.user_scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.01, 0, 0]),
                                target, np.eye(3).ravel(), np.array([0, 1, 0, 0.35], dtype=np.float32))
        viewer.sync()
        lag = (data.time - clock["sim"]) - (time.time() - clock["wall"])
        if lag > 0:
            time.sleep(lag)
        elif lag < -0.2:
            clock["wall"], clock["sim"] = time.time(), data.time
        return True

    for label, adv in trials:
        egg.reset()
        st = settings_for(adv)
        print(f"\n{label}: force {st['force']:.0f} N, stiffness {st['stiffness']:.0f} N/m ...")
        log = press_on(model, data, ctrl, R_down, egg, egg_xy, st, on_step if show else None)
        if log is None:
            return results
        print(f"  peak force on egg {egg.peak:.1f} N -> {'BROKEN' if egg.broken else 'intact'}")
        results.append((label, st, log, egg.peak, egg.broken))
        if show:
            t_end = data.time + 1.5                                # pause so you can see the egg colour
            while data.time < t_end and viewer.is_running():
                data.ctrl[:7] = ctrl.compute(data, ctrl.hand_pose(data)[0], R_down)
                mujoco.mj_step(model, data)
                on_step(ctrl.hand_pose(data)[0])
    if viewer is not None:
        viewer.close()
    return results


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"gently": "#4C9BE8", "normal": "#F2A541", "firmly": "#D1495B"}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for label, st, log, peak, broken in results:
        touch = log["t"][np.argmax(log["force"] > st["touch_force"])]
        ax.plot(log["t"] - touch, log["force"], color=colors[label],
                label=f"{label}: asked {st['force']:.0f} N, peak {peak:.1f} N, {'BROKEN' if broken else 'intact'}")
    ax.axhline(BREAK_FORCE, color="k", ls="--", lw=1)
    ax.annotate("egg breaks above this", (0.1, BREAK_FORCE + 0.5), fontsize=9)
    ax.set(xlim=(-0.5, 5), xlabel="time since first touch (s)", ylabel="force on egg (N)",
           title="Pressing on the egg")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "egg_press.png", dpi=130)
    print("\nSaved", OUT / "egg_press.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plots", action="store_true", help="no window")
    ap.add_argument("--ollama", action="store_true", help="parse with a local LLM")
    args = ap.parse_args()

    calib = json.load(open(ROOT / "outputs" / "calib" / "camera_calibration.json"))
    model, data = load_scene()
    with mujoco.Renderer(model, height=calib["height"], width=calib["width"]) as r:
        graph, _, _ = perceive(model, data, r, calib)
    part_a(graph, "ollama" if args.ollama else "rules")
    results = part_b(show=not args.plots)
    if results:
        plot(results)
