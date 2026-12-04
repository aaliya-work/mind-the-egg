"""See the impedance controller work.

  python scripts/test_impedance.py           live viewer, runs a loop of tests (watch the terminal for what's happening)
  python scripts/test_impedance.py --plots   no window: runs the tests, saves outputs/impedance/impedance_tests.png

Tests:
  HOLD    hand holds still; push the arm yourself and watch it spring back
  CIRCLE  hand follows the green target ball around a circle
  PRESS   hand comes down slowly until it touches the table, then its target is moved 2 cm
          further down. The table blocks the hand, so the spring pushes with about K x 2 cm.
          Soft vs medium vs stiff spring.

The green ball is only the TARGET (a drawing, no physics). During PRESS it sits 2 cm inside the
table on purpose: that gap is what makes the spring push.
"""
import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from gripper import CLOSED_PRESS, OPEN
from impedance import CartesianImpedance, contact_force_on

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "impedance"
OUT.mkdir(parents=True, exist_ok=True)

STIFFNESS = {"soft": 100.0, "medium": 300.0, "stiff": 1000.0}    # N/m
HOLD_POS = np.array([0.45, 0.0, 0.30])
CIRCLE_R, CIRCLE_PERIOD = 0.10, 4.0
PRESS_XY = np.array([0.30, -0.25])          # a clear spot on the table
PRESS_ABOVE_Z = 0.03                        # hand (ee_site) height to start the slow approach: fingertips ~2 cm up
APPROACH_SPEED = 0.005                      # m/s. The arm weighs ~7 kg at the hand, so faster = harder first hit
TOUCH_FORCE = 0.5                           # N. Above this we say "touching"
PRESS_DEPTH = 0.02                          # m. Target goes this far below the touch point


def setup():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "tabletop.xml"))
    data = mujoco.MjData(model)
    key = model.key("home").id
    data.qpos[:9] = model.key_qpos[key][:9]
    data.ctrl[:] = model.key_ctrl[key]
    mujoco.mj_forward(model, data)
    ctrl = CartesianImpedance(model, k_pos=STIFFNESS["medium"], q_posture=data.qpos[:7].copy())
    _, R_down = ctrl.hand_pose(data)        # keep the home orientation: gripper pointing down
    return model, data, ctrl, R_down


def smooth(a):
    a = np.clip(a, 0, 1)
    return a * a * (3 - 2 * a)              # eases in and out, no jerks


def lerp(a, b, s):
    return a + s * (b - a)


# Each target function gets (t, start position, state) and returns the target position.
# "state" holds what the robot senses (force, hand position) and lets a test remember things.
def hold(t, p0, s):
    if t > 12.0:
        s["done"] = True
    return lerp(p0, HOLD_POS, smooth(t / 2.0))


def circle(t, p0, s):
    if t > 10.0:
        s["done"] = True
    a = 2 * np.pi * t / CIRCLE_PERIOD
    on_circle = HOLD_POS + CIRCLE_R * np.array([np.cos(a) - 1, np.sin(a), 0])
    return lerp(p0, on_circle, smooth(t)) if t < 1.0 else on_circle


def press(t, p0, s):
    above = np.array([*PRESS_XY, PRESS_ABOVE_Z])
    if t < 3.0:                                                   # 1. move above the spot
        return lerp(p0, above, smooth(t / 3.0))
    if "t_touch" not in s:                                        # 2. come down slowly until we feel the table
        if s["force"] > TOUCH_FORCE:
            s["t_touch"], s["z_touch"], s["start"] = t, s["hand"][2], s["last_target"].copy()
        else:
            return above - np.array([0, 0, APPROACH_SPEED * (t - 3.0)])
    tt = t - s["t_touch"]
    down = np.array([*PRESS_XY, s["z_touch"] - PRESS_DEPTH])
    if tt < 1.0:                                                  # 3. move the target 2 cm into the table
        return lerp(s["start"], down, smooth(tt))
    if tt < 4.0:                                                  # 4. hold the press
        return down
    if tt < 5.5:                                                  # 5. lift off
        return lerp(down, above, smooth((tt - 4.0) / 1.5))
    s["done"] = True
    return above


def tests():
    """(name, target function, stiffness N/m, gripper ctrl in N: OPEN / CLOSED_PRESS)."""
    out = [("HOLD", hold, STIFFNESS["medium"], OPEN),
           ("CIRCLE", circle, STIFFNESS["medium"], OPEN)]
    out += [(f"PRESS ({name}, K = {k:.0f} N/m)", press, k, CLOSED_PRESS) for name, k in STIFFNESS.items()]
    return out


def run_test(model, data, ctrl, R_down, test, on_step=None, max_time=30.0):
    name, target_fn, k, grip = test
    ctrl.set_stiffness(k)
    data.ctrl[7] = grip
    p0, _ = ctrl.hand_pose(data)
    s = {"force": 0.0, "hand": p0, "last_target": p0.copy()}
    t0, dt = data.time, model.opt.timestep
    log = {"t": [], "err": [], "force": []}
    while not s.get("done") and data.time - t0 < max_time:
        t = data.time - t0
        s["force"] = contact_force_on(model, data, "table")
        s["hand"], _ = ctrl.hand_pose(data)
        p_target = target_fn(t, p0, s)
        v_target = (p_target - s["last_target"]) / dt              # how fast the target is moving
        s["last_target"] = p_target.copy()
        if s["force"] > TOUCH_FORCE:
            v_target = None             # blocked by something: the hand can't follow the target's speed, so don't ask it to
        data.ctrl[:7] = ctrl.compute(data, p_target, R_down, v_target)
        mujoco.mj_step(model, data)
        log["t"].append(t)
        log["err"].append(np.linalg.norm(p_target - ctrl.hand_pose(data)[0]))
        log["force"].append(contact_force_on(model, data, "table"))
        if on_step is not None and not on_step(p_target):
            return None, s
    return {k: np.array(v) for k, v in log.items()}, s


def press_summary(log, s, k):
    """Force while holding the press vs the spring prediction K x (how far the hand is blocked)."""
    tt = log["t"] - s["t_touch"]
    holding = (tt > 2.0) & (tt < 4.0)
    measured = log["force"][holding].mean()
    predicted = k * PRESS_DEPTH
    touching = tt > -0.05            # the touch is logged one step before we react to it
    first_hit = log["force"][touching & (tt < 1.0)].max()
    return measured, predicted, first_hit


# ---------------------------------------------------------------- live viewer
def live():
    model, data, ctrl, R_down = setup()
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True   # draw contact force arrows
        model.vis.map.force = 0.01                                      # arrow length per newton
        clock = {"wall": time.time(), "sim": data.time}

        def on_step(p_target):
            if not viewer.is_running():
                return False
            with viewer.lock():
                viewer.user_scn.ngeom = 1
                mujoco.mjv_initGeom(viewer.user_scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE,
                                    np.array([0.012, 0, 0]), p_target, np.eye(3).ravel(),
                                    np.array([0, 1, 0, 0.35], dtype=np.float32))
            viewer.sync()
            lag = (data.time - clock["sim"]) - (time.time() - clock["wall"])
            if lag > 0:
                time.sleep(lag)                                         # run at real-time speed
            elif lag < -0.2:
                clock["wall"], clock["sim"] = time.time(), data.time    # fell behind: resync
            return True

        notes = {
            "HOLD": "Push the arm: double-click a link, then Ctrl + right-drag. It gives way and springs back.",
            "CIRCLE": "The hand follows the green ball.",
            "PRESS": "Slow approach, then the green target goes 2 cm into the table (on purpose).\n"
                     "The hand stays on the surface and pushes with about K x 2 cm. Watch the force arrow.",
        }
        while viewer.is_running():
            for test in tests():
                name = test[0]
                print(f"\n=== {name} ===\n{notes[name.split(' ')[0]]}")
                log, s = run_test(model, data, ctrl, R_down, test, on_step)
                if log is None:
                    return
                if name.startswith("PRESS"):
                    f, f_pred, hit = press_summary(log, s, test[2])
                    print(f"  pressing force {f:5.1f} N (predicted {f_pred:4.1f} N); first touch peak {hit:5.1f} N")
                else:
                    print(f"  mean tracking error {1000 * log['err'][log['t'] > 2.0].mean():.1f} mm")


# ---------------------------------------------------------------- plots (no window)
def plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = {"soft": "#4C9BE8", "medium": "#F2A541", "stiff": "#D1495B"}

    for name in ["soft", "stiff"]:                                # circle tracking, soft vs stiff
        model, data, ctrl, R_down = setup()
        log, _ = run_test(model, data, ctrl, R_down, ("CIRCLE", circle, STIFFNESS[name], OPEN))
        ax1.plot(log["t"], 1000 * log["err"], color=colors[name], label=f"{name} (K = {STIFFNESS[name]:.0f} N/m)")
        print(f"circle, {name}: mean error {1000 * log['err'][log['t'] > 2].mean():.1f} mm")
    ax1.set(title="Following a moving target", xlabel="time (s)", ylabel="distance from target (mm)")
    ax1.legend(frameon=False)

    for test in tests():                                          # pressing, time measured from first touch
        if not test[0].startswith("PRESS"):
            continue
        name = test[0].split("(")[1].split(",")[0]
        model, data, ctrl, R_down = setup()
        log, s = run_test(model, data, ctrl, R_down, test)
        f, f_pred, hit = press_summary(log, s, test[2])
        tt = log["t"] - s["t_touch"]
        keep = tt > -1.0
        ax2.plot(tt[keep], log["force"][keep], color=colors[name], label=f"{name}: {f:.1f} N (first touch {hit:.0f} N)")
        ax2.hlines(f_pred, 1.0, 4.0, colors=colors[name], linestyles="dashed", linewidth=1)
        print(f"press, {name}: holding {f:.1f} N, predicted {f_pred:.1f} N, first-touch peak {hit:.1f} N")
    ax2.set(title="Pressing on the table (dashed = K x 2 cm)",
            xlabel="time since first touch (s)", ylabel="contact force (N)")
    ax2.legend(frameon=False)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT / "impedance_tests.png", dpi=130)
    print("Saved", OUT / "impedance_tests.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plots", action="store_true", help="no window; save plots instead")
    plots() if parser.parse_args().plots else live()
