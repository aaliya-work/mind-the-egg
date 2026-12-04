"""Phase 5: the robot's moves (skills) and a runner that turns a typed command into motion.

Skills: pick, place (in / on / next to), push (next to), wipe (with a held tool), press.
Every skill uses the impedance controller, with the adverb's settings:
  move_speed      how fast to move through free space
  approach_speed  how fast to come down the last few cm (slow = soft first touch)
  force           how hard to push/place once touching (target goes force/K past the touch point)
  stiffness       K = force / 2 cm
  grip            squeeze force per finger when holding
After the action the camera looks again and checks whether it worked (e.g. "egg inside bowl").
"""
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from adverbs import parse_command
from egg import Egg
from gripper import CLOSED_PRESS, OPEN
from impedance import CartesianImpedance
from scene_graph import load_scene, perceive

ROOT = Path(__file__).resolve().parent.parent
MAX_OPENING = 0.075          # m, widest thing the fingers can close around (8 cm travel, minus margin)
CLEARANCE = 0.08             # m, height above things when moving across the table
HOME_POS = np.array([0.45, 0.0, 0.45])   # where the hand waits between commands (out of the camera's way)
ASSUMED_FRICTION = 0.25      # grip planning assumes slippery objects (eggshell ~0.12-0.30)


def smooth(a):
    a = np.clip(a, 0, 1)
    return a * a * a * (10 - 15 * a + 6 * a * a)          # smooth start and stop (minimum jerk)


def rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rot_interp(R0, R1, s):
    """Rotation part way (s = 0..1) from R0 to R1."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, (R1 @ R0.T).ravel())
    w = np.zeros(3)
    mujoco.mju_quat2Vel(w, q, 1.0)
    angle = np.linalg.norm(w)
    if angle < 1e-9:
        return R0
    qs, M = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(qs, w / angle, s * angle)
    mujoco.mju_quat2Mat(M, qs)
    return M.reshape(3, 3) @ R0


class Robot:
    def __init__(self, model, data, calib, viewer=None, video=None, speed=1.0):
        self.m, self.d, self.calib = model, data, calib
        self.speed = speed                              # 2 = viewer and video run at twice real time
        self.ctrl = CartesianImpedance(model, q_posture=data.qpos[:7].copy())
        _, self.R_down = self.ctrl.hand_pose(data)        # gripper pointing down, fingers along world x
        self.target = self.ctrl.hand_pose(data)[0]
        self.R = self.R_down.copy()
        self.egg = Egg(model)
        self.viewer, self.video = viewer, video
        self.robot_bodies = {model.body(n).id for n in ["hand", "left_finger", "right_finger", "link7", "link6"]}
        self.log = {"t": [], "egg": [], "robot_contact": [], "held_contact": []}
        self.held = None
        self._clock = (time.time(), data.time)
        self._next_frame = 0.0
        self.stats = {}                                   # measured numbers for evaluation (e.g. push force)

    # ---------------------------------------------------------------- sensing
    def contact_force(self, body_a=None, body_b=None):
        """Total normal contact force between two sets of bodies.
        body_a = None means 'the robot'; body_b = None means 'anything that is not the robot'."""
        m, d = self.m, self.d
        A = self.robot_bodies if body_a is None else {m.body(body_a).id}
        B = None if body_b is None else {m.body(body_b).id}
        total, f6 = 0.0, np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            for x, y in ((b1, b2), (b2, b1)):
                if x in A and (y not in self.robot_bodies if B is None else y in B) and y not in A:
                    mujoco.mj_contactForce(m, d, i, f6)
                    total += abs(f6[0])
                    break
        return total

    def wrist_force_z(self, seconds=0.2):
        """Downward force measured at the wrist (N), averaged; the hand's own weight is included."""
        sid = self.m.sensor("wrist_force").id
        adr = self.m.sensor_adr[sid]
        R = self.d.site("ft_site").xmat.reshape(3, 3)
        vals = []
        for _ in range(int(seconds / self.m.opt.timestep)):
            self.step(self.target, self.R)
            vals.append((R @ self.d.sensordata[adr:adr + 3])[2])
        return float(np.mean(vals))

    # ---------------------------------------------------------------- one control step
    def step(self, target, R=None, vel=None):
        R = self.R if R is None else R
        self.target, self.R = target, R
        self.d.ctrl[:7] = self.ctrl.compute(self.d, target, R, vel)
        mujoco.mj_step(self.m, self.d)
        self.egg.update(self.d)
        self.log["t"].append(self.d.time)
        self.log["egg"].append(self.egg.robot_force(self.d))
        self.log["robot_contact"].append(self.contact_force())
        self.log["held_contact"].append(self.contact_force(self.held) if self.held else 0.0)
        self._show()

    def _show(self):
        d = self.d
        if self.video is not None and d.time >= self._next_frame:
            self.video.frame(self.m, d)
            self._next_frame = d.time + self.speed / 30       # video plays at 30 fps, so this is `speed` x real time
        if self.viewer is not None:
            if not self.viewer.is_running():
                raise KeyboardInterrupt
            if int(d.time / self.m.opt.timestep) % 8 == 0:                   # draw at ~60 Hz
                self.viewer.sync()
                lag = (d.time - self._clock[1]) / self.speed - (time.time() - self._clock[0])
                if lag > 0:
                    time.sleep(lag)
                elif lag < -0.2:
                    self._clock = (time.time(), d.time)

    def wait(self, seconds):
        for _ in range(int(seconds / self.m.opt.timestep)):
            self.step(self.target, self.R)

    # ---------------------------------------------------------------- motions
    def move(self, goal, R_goal=None, speed=0.1):
        """Smooth straight-line move of the hand to goal (and rotate to R_goal)."""
        R_goal = self.R if R_goal is None else R_goal
        p0, R0 = self.target.copy(), self.R.copy()
        dist = np.linalg.norm(goal - p0)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (R_goal @ R0.T).ravel())
        w = np.zeros(3)
        mujoco.mju_quat2Vel(w, q, 1.0)
        T = max(0.4, dist / speed, np.linalg.norm(w) / 1.5)
        dt = self.m.opt.timestep
        prev = p0.copy()
        for k in range(int(T / dt)):
            s = smooth((k + 1) * dt / T)
            p = p0 + s * (goal - p0)
            self.step(p, rot_interp(R0, R_goal, s), (p - prev) / dt)
            prev = p
        self.wait(0.15)

    def descend_until_touch(self, z_min, speed, force_fn, threshold):
        """Move straight down at `speed` until force_fn() > threshold or z_min is reached. Returns touch height or None."""
        dt = self.m.opt.timestep
        p = self.target.copy()
        v = np.array([0, 0, -speed])
        while p[2] > z_min:
            if force_fn() > threshold:
                return self.ctrl.hand_pose(self.d)[0][2]
            p = p + v * dt
            self.step(p, self.R, v)
        self.wait(0.3)
        return None

    def press_to(self, z_touch, st, hold=0.5):
        """After touching, move the target force/K below the touch point: the spring then pushes with `force`."""
        self.ctrl.set_stiffness(st["stiffness"])
        start = self.target.copy()
        goal = np.array([start[0], start[1], z_touch - st["force"] / st["stiffness"]])
        T, dt = 0.8, self.m.opt.timestep
        for k in range(int(T / dt)):
            self.step(start + smooth((k + 1) * dt / T) * (goal - start))
        # hold, and measure the push: force between the held object (or the hand) and what it presses on
        forces = []
        for _ in range(int(hold / dt)):
            self.step(self.target, self.R)
            forces.append(self.contact_force(self.held) if self.held else self.contact_force())
        self.stats["press_force_N"] = round(float(np.mean(forces[len(forces) // 2:])), 2)

    def gripper(self, force, wait=0.8):
        self.d.ctrl[7] = force
        self.wait(wait)


# ---------------------------------------------------------------- skills
def obj_info(graph, name):
    return next((o for o in graph["objects"] if o["name"] == name), None)


def grasp_yaw(o, graph=None):
    """Fingers close along the hand's y-axis, which points along world x at yaw 0.
    Prefer closing across the narrow side. If an open finger would come within 3 cm of a neighbour
    (e.g. the bowl rim), try other angles in 15 deg steps that still fit the object, and take the clearest."""
    sx, sy = o["size"][0], o["size"][1]
    preferred = 0.0 if sx <= sy else np.pi / 2

    def width(yaw):                                   # object width along the finger direction
        return abs(sx * np.cos(yaw)) + abs(sy * np.sin(yaw))

    def clearance(yaw):
        axis = np.array([np.cos(yaw), np.sin(yaw)])   # finger opening direction (world x at yaw 0)
        fingers = [np.array(o["center"][:2]) + k * 0.07 * axis for k in (-1, 1)]   # open finger edge + margin
        gaps = [np.linalg.norm(f - np.array(q["center"][:2])) - 0.5 * max(q["size"][:2])
                for f in fingers for q in graph["objects"] if q["name"] != o["name"]]
        return min(gaps) if gaps else 1.0

    if graph is None or clearance(preferred) > 0.03:
        return preferred
    options = [preferred + k * np.pi / 12 for k in range(-6, 6)]
    options = [y for y in options if width(y) <= MAX_OPENING]
    return max(options, key=clearance) if options else preferred


def pick(robot, graph, name, st, grasp_z=None):
    o = obj_info(graph, name)
    width = min(o["size"][0], o["size"][1])
    if width > MAX_OPENING:
        return False, f"{name} is {100 * width:.0f} cm wide, too big for the gripper"
    yaw = grasp_yaw(o, graph)
    cx, cy, cz = o["center"]
    robot.ctrl.set_stiffness(st["stiffness"] if st["stiffness"] > 300 else 300)   # stiff enough to follow the path
    robot.gripper(OPEN, wait=0.2)
    z_grasp = max(cz if grasp_z is None else grasp_z, 0.018)       # fingertips stay ~1 cm above the table
    for attempt in range(2):
        R = rot_z(yaw) @ robot.R_down
        robot.move(np.array([cx, cy, o["top_z"] + CLEARANCE]), R, st["move_speed"])
        robot.move(np.array([cx, cy, o["top_z"] + 0.015]), R, st["move_speed"])
        robot.descend_until_touch(z_grasp, st["approach_speed"] * 2, lambda: robot.contact_force(), 1.0)
        # Did a finger land on something else (e.g. the bowl rim) instead of reaching grasp height?
        bumped = robot.target[2] > z_grasp + 0.01 and robot.contact_force() > robot.contact_force(None, name) + 0.5
        if not bumped:
            break
        robot.move(np.array([cx, cy, o["top_z"] + CLEARANCE]), R, st["move_speed"])     # back up, turn 90 deg, retry
        yaw += np.pi / 2
    f_before = robot.wrist_force_z()
    robot.gripper(st["grip"], wait=1.0)                            # close and squeeze
    robot.held = name
    robot.held_below = robot.target[2] - o["bottom_z"]           # how far the object hangs below the hand point
    z0 = robot.d.body(name).xpos[2]
    # Lift 2 cm and weigh the object with the wrist force sensor. A slippery object needs
    # grip >= weight / (2 x friction); we assume slippery (friction 0.25) and add a 2.5x margin.
    robot.move(robot.target + np.array([0, 0, 0.02]), R, 0.05)
    weight = max(robot.wrist_force_z() - f_before, 0.0)
    needed = 2.5 * weight / (2 * ASSUMED_FRICTION)
    grip_msg = f"{st['grip']:.0f} N per finger"
    if needed > st["grip"]:
        robot.gripper(needed, wait=0.3)
        grip_msg = f"{needed:.1f} N per finger (raised from {st['grip']:.0f} N: it weighs {1000 * weight / 9.81:.0f} g)"
    robot.move(robot.target + np.array([0, 0, CLEARANCE + 0.02]), R, st["move_speed"])
    lifted = robot.d.body(name).xpos[2] - z0
    if lifted < 0.04:
        robot.held = None
        return False, f"{name} slipped (lifted only {100 * lifted:.1f} cm)"
    return True, f"picked up {name} with {grip_msg}"


def release_on(robot, st, support=None):
    """Lower the held object until it touches something, push with st['force'], let go, back off."""
    held = robot.held
    touch = robot.descend_until_touch(0.0, st["approach_speed"], lambda: robot.contact_force(held, support), st["touch_force"])
    if touch is None:
        return False
    robot.press_to(touch, st, hold=0.5)
    # Open only a little (fingers move ~2 cm/s at 2 N): a wide, hard opening can jam the fingers
    # against nearby walls (e.g. inside the bowl) and drag things along when the hand lifts.
    robot.gripper(-2.0, wait=0.5)
    robot.held = None
    robot.ctrl.set_stiffness(300)
    robot.move(robot.target + np.array([0, 0, CLEARANCE]), None, st["move_speed"])
    robot.gripper(OPEN, wait=0.2)
    return True


def next_to_spot(graph, name, target):
    """A free spot on the table beside `target`, on the side facing `name`."""
    o, t = obj_info(graph, name), obj_info(graph, target)
    d = np.subtract(o["center"][:2], t["center"][:2])
    d = d / (np.linalg.norm(d) + 1e-9)
    gap = 0.5 * (max(t["size"][:2]) + max(o["size"][:2])) + 0.02
    return np.array(t["center"][:2]) + gap * d


def free_spot(graph, name, min_gap=0.10):
    """A clear spot on the table for `name`: at least min_gap from every other object, close to the robot's front."""
    others = [np.array(o["center"][:2]) for o in graph["objects"] if o["name"] != name]
    best, best_score = None, -1e9
    for x in np.arange(0.30, 0.66, 0.02):
        for y in np.arange(-0.30, 0.31, 0.02):
            p = np.array([x, y])
            gap = min(np.linalg.norm(p - q) for q in others) if others else 1.0
            if gap < min_gap:
                continue
            score = -np.linalg.norm(p - np.array([0.45, 0.0]))          # prefer the middle of the work area
            if score > best_score:
                best, best_score = p, score
    return best


def place(robot, graph, name, target, relation, st):
    ok, msg = pick(robot, graph, name, st)
    if not ok:
        return ok, msg
    held_h = obj_info(graph, name)["size"][2]
    if target in (None, "table"):
        xy, support, top = free_spot(graph, name), None, 0.0
        if xy is None:
            return False, "no free space on the table"
    elif relation == "next to":
        xy, support = next_to_spot(graph, name, target), None
        top = 0.0
    else:
        t = obj_info(graph, target)
        xy, support, top = np.array(t["center"][:2]), target, t["top_z"]
    land = top                                        # height where the object will touch down
    if relation == "in" and target not in (None, "table"):
        land = obj_info(graph, target)["bottom_z"] + 0.01      # inside a container: its floor, not its rim
        land = max(land, max([o["top_z"] for o in graph["objects"]                     # ...or whatever is already in it
                              if (o["name"], target) in {(r["subject"], r["object"]) for r in graph["relations"]
                                                         if r["relation"] == "inside"}], default=land))
    above = np.array([*xy, top + held_h + CLEARANCE])
    robot.move(np.array([*robot.target[:2], above[2]]), None, st["move_speed"])
    robot.move(above, None, st["move_speed"])
    # come down at normal speed until the object is ~2 cm above where it will land; only the last 2 cm are slow
    robot.move(np.array([*xy, land + robot.held_below + 0.02]), None, st["move_speed"])
    if not release_on(robot, st, None):          # stop at the first thing it touches (could be something already in the bowl)
        return False, f"never touched the {target}"
    return True, f"put {name} {relation} {target}"


def push(robot, graph, name, target, st):
    o = obj_info(graph, name)
    goal = next_to_spot(graph, name, target)
    start_xy = np.array(o["center"][:2])
    d = goal - start_xy
    dist = np.linalg.norm(d)
    d = d / (dist + 1e-9)
    half = 0.5 * max(o["size"][:2])
    behind = start_xy - d * (half + 0.03)                         # stand behind the object
    yaw = np.arctan2(d[1], d[0]) + np.pi / 2                       # finger line across the push direction
    R = rot_z(yaw) @ robot.R_down
    robot.gripper(CLOSED_PRESS, wait=0.2)
    robot.ctrl.set_stiffness(st["stiffness"])
    robot.move(np.array([*behind, o["top_z"] + CLEARANCE]), R, st["move_speed"])
    z_push = max(o["center"][2], 0.02)
    robot.descend_until_touch(z_push, st["approach_speed"] * 2, lambda: robot.contact_force(), 1.0)
    end = np.array([*(goal - d * (half + 0.012)), robot.target[2]])     # fingertips end at the near face of the goal spot
    n0 = len(robot.log["t"])
    robot.move(end, None, min(st["move_speed"], 0.08))             # push at no more than 8 cm/s
    robot.wait(1.0)                                                # a soft (gentle) spring lags behind: let it catch up
    robot.stats["push_peak_N"] = round(float(np.max(robot.log["robot_contact"][n0:])), 2)
    robot.move(robot.target + np.array([0, 0, CLEARANCE]), None, st["move_speed"])
    return True, f"pushed {name} next to {target}"


def wipe(robot, graph, tool, surface, st):
    o = obj_info(graph, tool)
    home_xy = np.array(o["center"][:2])
    # Hold the tool near its top so most of it sticks out below the fingertips, and squeeze hard
    # enough that the downward push can pass through the fingers: 2 x friction x grip >= force.
    st = dict(st, grip=max(st["grip"], st["force"] / (2 * 0.3)))
    ok, msg = pick(robot, graph, tool, st, grasp_z=o["top_z"] - 0.004)
    if not ok:
        return ok, msg
    robot.move(np.array([*robot.target[:2], robot.held_below + 0.02]), None, st["move_speed"])   # fast to 2 cm above
    touch = robot.descend_until_touch(0.0, st["approach_speed"], lambda: robot.contact_force(tool), st["touch_force"])
    if touch is None:
        return False, f"{tool} never touched the {surface}"
    robot.press_to(touch, st, hold=0.3)
    # Wipe in a zig-zag. While sliding, table friction drags the sponge and the push drops, so we
    # correct the height with the measured force (simple force feedback):
    #   z_target -= (wanted force - measured force) / (K * tau) * dt
    z_cmd = robot.target[2]
    n0 = len(robot.log["t"])
    dt, tau, K = robot.m.opt.timestep, 0.1, st["stiffness"]
    speed = min(st["move_speed"], 0.05)
    path = [(dx, dy) for dy in (-0.03, 0.0, 0.03) for dx in (-0.05, 0.05)]   # 10 cm x 6 cm
    for dx, dy in path:
        start, goal = robot.target[:2].copy(), home_xy + np.array([dx, dy])
        T = max(0.6, np.linalg.norm(goal - start) / speed)
        for k in range(int(T / dt)):
            xy = start + smooth((k + 1) * dt / T) * (goal - start)
            f = robot.contact_force(tool)
            z_cmd -= (st["force"] - f) / (K * tau) * dt
            z_cmd = float(np.clip(z_cmd, touch - 0.06, touch + 0.01))
            robot.step(np.array([*xy, z_cmd]))
    wipe_force = np.array(robot.log["held_contact"][n0:])
    robot.stats["wipe_force_N"] = round(float(wipe_force.mean()), 2)
    robot.move(np.array([*home_xy, z_cmd]), None, 0.05)
    robot.gripper(OPEN, wait=0.6)
    robot.held = None
    robot.ctrl.set_stiffness(300)
    robot.move(robot.target + np.array([0, 0, CLEARANCE]), None, st["move_speed"])
    return True, (f"wiped the {surface} with the {tool}, pressing {wipe_force.mean():.1f} N on average "
                  f"(asked {st['force']:.0f} N)")


# ---------------------------------------------------------------- run a typed command
def check_result(cmd, graph_after, robot):
    """Look again with the camera and decide whether the command worked."""
    rels = {(r["subject"], r["relation"], r["object"]) for r in graph_after["relations"]}
    a, obj, tgt, rel = cmd["action"], cmd["object"], cmd["target"], cmd["relation"]
    if robot.egg.broken:
        return False, "the egg broke"
    if a == "place" and rel == "in":
        # inside directly, or sitting on something that is inside (egg on the sponge in the bowl)
        inside = (obj, "inside", tgt) in rels or any((obj, "on", x) in rels and (x, "inside", tgt) in rels
                                                     for x in {r[2] for r in rels})
        return inside, f"{obj} inside {tgt}?"
    if a == "place" and rel == "on":
        on = (obj, "on", tgt) in rels
        if not on:              # both inside the bowl (egg on the sponge in the bowl): check it sits over and above it
            o, t = obj_info(graph_after, obj), obj_info(graph_after, tgt)
            same_box = any((obj, "inside", c) in rels and (tgt, "inside", c) in rels for c in {r[2] for r in rels})
            on = bool(o and t and same_box and o["center"][2] > t["top_z"] - 0.01 and
                      all(abs(o["center"][i] - t["center"][i]) < 0.5 * t["size"][i] + 0.01 for i in (0, 1)))
        return on, f"{obj} on {tgt}?"
    if a == "place" and tgt in (None, "table"):
        return (obj, "on", "table") in rels, f"{obj} on table?"
    if a in ("place", "push") and rel == "next to":
        o, t = obj_info(graph_after, obj), obj_info(graph_after, tgt)
        gap = np.linalg.norm(np.subtract(o["center"][:2], t["center"][:2])) - 0.5 * (max(o["size"][:2]) + max(t["size"][:2]))
        return gap < 0.05, f"{obj} within 5 cm of {tgt}? (gap {100 * gap:.1f} cm)"
    return True, "no check for this action"


def first_touch_peak(robot):
    """Highest robot contact force in the 0.3 s after the robot first touches anything (how hard the first hit was)."""
    f = np.array(robot.log["robot_contact"])
    hit = np.nonzero(f > 0.5)[0]
    if len(hit) == 0:
        return 0.0
    i = hit[0]
    return float(f[i:i + int(0.3 / robot.m.opt.timestep)].max())


def run_command(text, viewer=None, video=None, model=None, data=None, parser="rules", speed=1.0,
                previous_object=None):
    """Perceive -> parse -> act -> perceive again -> check. Returns a result dict."""
    calib = json.load(open(ROOT / "outputs" / "calib" / "camera_calibration.json"))
    if model is None:
        model, data = load_scene()
    with mujoco.Renderer(model, height=calib["height"], width=calib["width"]) as r:
        graph, _, _ = perceive(model, data, r, calib)
    cmd = parse_command(text, graph, parser, previous_object)
    st = cmd["settings"]
    result = {"command": text, "action": cmd["action"], "object": cmd["object"], "target": cmd["target"],
              "relation": cmd.get("relation"), "adverbs": cmd["adverbs"], "note": st.get("note", ""),
              "parser": cmd.get("parser", parser)}
    if cmd["problems"]:
        result.update(ok=False, message="; ".join(cmd["problems"]))
        return result

    robot = Robot(model, data, calib, viewer, video, speed)
    t0 = data.time
    a = cmd["action"]
    if a == "place" or (a == "pick" and cmd["target"]):
        ok, msg = place(robot, graph, cmd["object"], cmd["target"], cmd["relation"] or "on", st)
    elif a == "pick":
        ok, msg = pick(robot, graph, cmd["object"], st)
        if ok:                                                     # nothing to put it on: put it back down
            release_on(robot, st)
            msg += " and put it back down"
    elif a == "push":
        ok, msg = push(robot, graph, cmd["object"], cmd["target"], st)
    elif a == "wipe":
        ok, msg = wipe(robot, graph, cmd["object"], cmd["target"] or "table", st)
    else:
        ok, msg = False, f"no skill for '{a}' yet"
    # park the arm at its start pose so it doesn't block the camera
    robot.ctrl.set_stiffness(300)
    robot.gripper(OPEN, wait=0.2)
    robot.move(robot.target + np.array([0, 0, 0.0 if robot.target[2] > 0.3 else 0.12]), None, 0.1)
    robot.move(HOME_POS, robot.R_down, 0.15)
    robot.wait(0.5)

    with mujoco.Renderer(model, height=calib["height"], width=calib["width"]) as r:
        graph_after, _, _ = perceive(model, data, r, calib)
    worked, question = check_result(cmd, graph_after, robot) if ok else (False, "")
    egg = np.array([0.0])
    result.update(ok=bool(ok and worked), message=msg, check=question, time_s=round(data.time - t0, 1),
                  egg_peak_N=round(robot.egg.peak, 1), egg_broken=robot.egg.broken,
                  settings={k: st[k] for k in ("force", "stiffness", "grip", "approach_speed", "move_speed")},
                  stats=robot.stats, first_touch_N=round(first_touch_peak(robot), 2))
    return result
