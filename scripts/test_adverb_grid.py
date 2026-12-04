"""Test many scenarios: every adverb x several objects, pressing on each object.

  python scripts/test_adverb_grid.py                      run all, no window (takes a few minutes)
  python scripts/test_adverb_grid.py --watch egg roughly  watch one scenario in the viewer

For each (object, adverb) it records:
  push   steady force while pressing (should match the adverb's force setting)
  hit    highest force at the first touch (depends on approach speed)
  egg    BROKEN if the force on the egg ever went over 39 N (real egg number)
Safety is on by default: near the egg the robot never approaches faster than 5 mm/s.
  --no-safety   turn that off (then "roughly" breaks the egg)
Saves outputs/grid/results.csv and outputs/grid/grid.png
"""
import argparse
import csv
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from adverbs import settings_for
from gripper import CLOSED_PRESS
from egg import BREAK_FORCE, Egg
from impedance import CartesianImpedance
from scene_graph import load_scene
from test_phase4 import press_on

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "grid"
OUT.mkdir(parents=True, exist_ok=True)

OBJECTS = ["egg", "box", "sponge", "block_blue"]
ADVERBS = ["gently", "carefully", "slowly", "normal", "quickly", "firmly", "hard", "roughly"]


class ObjectForce:
    """Force from the robot on any object (same interface as Egg, but it never breaks)."""

    def __init__(self, model, body):
        self.model, self.body = model, model.body(body).id
        self.robot = {model.body(n).id for n in ["hand", "left_finger", "right_finger", "link7"]}
        self.peak, self.broken = 0.0, False

    def update(self, data):
        total, f6 = 0.0, np.zeros(6)
        for i in range(data.ncon):
            c = data.contact[i]
            b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
            if (b1 == self.body and b2 in self.robot) or (b2 == self.body and b1 in self.robot):
                mujoco.mj_contactForce(self.model, data, i, f6)
                total += abs(f6[0])
        self.peak = max(self.peak, total)
        return total


def run_one(obj, adverb, viewer=None, safety=True):
    model, data = load_scene()
    ctrl = CartesianImpedance(model, q_posture=data.qpos[:7].copy())
    _, R_down = ctrl.hand_pose(data)
    data.ctrl[7] = CLOSED_PRESS                                     # fingers closed, press with the fingertips
    sensor = Egg(model) if obj == "egg" else ObjectForce(model, obj)
    st = settings_for([] if adverb == "normal" else [adverb], obj, safety)
    on_step = None
    if viewer is not None:
        clock = {"wall": time.time(), "sim": data.time}
        def on_step(target):
            if not viewer.is_running():
                return False
            viewer.sync()
            lag = (data.time - clock["sim"]) - (time.time() - clock["wall"])
            if lag > 0:
                time.sleep(lag)
            return True
    t0 = data.time
    log = press_on(model, data, ctrl, R_down, sensor, data.body(obj).xpos[:2].copy(), st, on_step)
    if log is None:
        return None
    pushing = log["force"] > st["touch_force"]
    touch_i = np.argmax(pushing)
    t_rel = log["t"] - log["t"][touch_i]
    hit = log["force"][touch_i:touch_i + int(0.3 / model.opt.timestep)].max()      # first 0.3 s after touch
    steady = log["force"][(t_rel > 1.5) & (t_rel < 3.0)].mean()
    return {"object": obj, "adverb": adverb, "asked_N": st["force"], "approach_mm_s": 1000 * st["approach_speed"],
            "push_N": round(float(steady), 2), "hit_N": round(float(hit), 2), "peak_N": round(sensor.peak, 2),
            "broken": sensor.broken, "time_s": round(data.time - t0, 1), "note": st["note"]}


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    for ax, key, title in [(axes[0], "push_N", "Steady push (N): set by the adverb's force"),
                           (axes[1], "peak_N", f"Highest force (N): first touch. Egg breaks above {BREAK_FORCE:.0f} N")]:
        M = np.array([[next(r[key] for r in rows if r["object"] == o and r["adverb"] == a) for a in ADVERBS] for o in OBJECTS])
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=45)
        for i, o in enumerate(OBJECTS):
            for j, a in enumerate(ADVERBS):
                r = next(r for r in rows if r["object"] == o and r["adverb"] == a)
                txt = f"{M[i, j]:.1f}" + ("\nBROKEN" if r["broken"] and key == "peak_N" else "")
                ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] > 27 else "black",
                        fontweight="bold" if r["broken"] and key == "peak_N" else "normal")
        ax.set(xticks=range(len(ADVERBS)), xticklabels=ADVERBS, yticks=range(len(OBJECTS)), yticklabels=OBJECTS, title=title)
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(OUT / "grid.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-safety", action="store_true", help="turn off the fragile-object slow-down")
    ap.add_argument("--watch", nargs=2, metavar=("OBJECT", "ADVERB"), help="watch one scenario in the viewer")
    args = ap.parse_args()

    if args.watch:
        obj, adv = args.watch
        print(f"Watching: {adv} press on {obj}")
        m, d = load_scene()
        with mujoco.viewer.launch_passive(m, d) as v:
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
            m.vis.map.force = 0.005
            ctrl = CartesianImpedance(m, q_posture=d.qpos[:7].copy())
            _, R = ctrl.hand_pose(d)
            d.ctrl[7] = CLOSED_PRESS
            sensor = Egg(m) if obj == "egg" else ObjectForce(m, obj)
            st = settings_for([] if adv == "normal" else [adv], obj, not args.no_safety)
            if st["note"]:
                print(st["note"])
            clock = {"wall": time.time(), "sim": d.time}
            def on_step(target):
                if not v.is_running():
                    return False
                v.sync()
                lag = (d.time - clock["sim"]) - (time.time() - clock["wall"])
                if lag > 0:
                    time.sleep(lag)
                return True
            press_on(m, d, ctrl, R, sensor, d.body(obj).xpos[:2].copy(), st, on_step)
            print(f"peak force {sensor.peak:.1f} N" + (" -> BROKEN" if sensor.broken else ""))
            while v.is_running():
                d.ctrl[:7] = ctrl.compute(d, ctrl.hand_pose(d)[0], R)
                mujoco.mj_step(m, d)
                on_step(None)
    else:
        rows = []
        print(f"{'object':11s} {'adverb':10s} {'asked':>6s} {'push':>6s} {'hit':>6s} {'peak':>6s}  egg")
        for obj in OBJECTS:
            for adv in ADVERBS:
                r = run_one(obj, adv, safety=not args.no_safety)
                rows.append(r)
                print(f"{obj:11s} {adv:10s} {r['asked_N']:6.1f} {r['push_N']:6.1f} {r['hit_N']:6.1f} {r['peak_N']:6.1f}"
                      f"  {'BROKEN' if r['broken'] else ''} {r['note']}", flush=True)
        with open(OUT / "results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        plot(rows)
        print("Saved", OUT / "results.csv", "and", OUT / "grid.png")
