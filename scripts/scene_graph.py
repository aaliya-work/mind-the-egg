"""Phase 2: camera image -> list of objects with 3D positions -> relations (a scene graph).

Steps:
  1. Render colour, depth and an object mask image from front_cam.
  2. For each object's pixels, use depth + the camera lens numbers (K) to get 3D points in the camera frame.
  3. Move the points into the robot base frame with the calibration from Phase 1 (T_base_cam).
  4. Per object: centre, size, top height, colour name.
  5. Relations by simple rules: "on" (sits on top of), "inside" (inside the bowl), "near".
  6. Compare every position with the truth from MuJoCo, save JSON + pictures.

The masks come from MuJoCo's segmentation image (it knows which pixel belongs to which object).
That keeps perception from being the weak point for now; a real detector can replace it later.

Run from the project folder:
  python scripts/scene_graph.py             stack some objects (egg in bowl, red block on box), then perceive
  python scripts/scene_graph.py --as-is     perceive the scene exactly as it is in tabletop.xml
"""
import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "scene_graph"
OUT.mkdir(parents=True, exist_ok=True)

OBJECTS = ["egg", "box", "sponge", "block_red", "block_green", "block_blue", "bowl"]
CONTAINERS = ["bowl"]
COLOR_NAMES = {"red": (200, 40, 40), "green": (40, 180, 60), "blue": (40, 80, 210), "yellow": (230, 210, 60),
               "orange": (210, 100, 60), "white": (235, 230, 215), "light blue": (90, 170, 220)}


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


# ---------------------------------------------------------------- scene setup
def load_scene():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "tabletop.xml"))
    data = mujoco.MjData(model)
    key = model.key("home").id
    data.qpos[:9] = model.key_qpos[key][:9]
    data.ctrl[:] = model.key_ctrl[key]
    mujoco.mj_forward(model, data)
    return model, data


def place(model, data, body, xyz):
    """Teleport a free object to a position (upright)."""
    adr = model.jnt_qposadr[model.body_jntadr[model.body(body).id]]
    data.qpos[adr:adr + 3] = xyz
    data.qvel[model.jnt_dofadr[model.body_jntadr[model.body(body).id]]:][:6] = 0


def stack_demo(model, data):
    """Make the scene more interesting: egg in the bowl, red block on the box."""
    bowl = data.body("bowl").xpos
    box = data.body("box").xpos
    place(model, data, "egg", [bowl[0], bowl[1], 0.04])
    place(model, data, "block_red", [box[0], box[1], 0.10])


def settle(model, data, seconds=1.5):
    """Let objects fall and come to rest. The arm holds itself up with gravity compensation."""
    for _ in range(int(seconds / model.opt.timestep)):
        data.ctrl[:7] = data.qfrc_bias[:7]
        mujoco.mj_step(model, data)


# ---------------------------------------------------------------- perception
def render(model, data, renderer):
    renderer.update_scene(data, camera="front_cam")
    rgb = renderer.render().copy()
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera="front_cam")
    depth = renderer.render().copy()                       # metres along the camera's viewing axis
    renderer.disable_depth_rendering()
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera="front_cam")
    seg = renderer.render()[..., 0].copy()                 # geom id per pixel, -1 = nothing
    renderer.disable_segmentation_rendering()
    return rgb, depth, seg


def object_masks(model, seg):
    """One boolean mask per object (the bowl is made of 9 geoms; they all count as 'bowl')."""
    geom_body = np.append(model.geom_bodyid, -1)           # index -1 (background) -> -1
    body_img = geom_body[seg]
    return {name: body_img == model.body(name).id for name in OBJECTS}


def backproject(mask, depth, K, T_base_cam):
    """Pixels of one object -> 3D points in the robot base frame."""
    v, u = np.nonzero(mask)
    z = depth[v, u]
    x = (u + 0.5 - K[0, 2]) * z / K[0, 0]                  # +0.5: the centre of the pixel
    y = (v + 0.5 - K[1, 2]) * z / K[1, 1]
    pts_cam = np.stack([x, y, z, np.ones_like(z)])
    return (T_base_cam @ pts_cam)[:3].T


def color_name(rgb_pixels):
    mean = rgb_pixels.mean(0)
    return min(COLOR_NAMES, key=lambda n: np.linalg.norm(mean - np.array(COLOR_NAMES[n])))


def describe(name, pts, rgb_pixels, table_z):
    lo, hi = np.percentile(pts, 2, axis=0), np.percentile(pts, 98, axis=0)   # ignore a few edge pixels
    # The camera only sees the top and the front, so the bottom of an object is taken from
    # the lowest visible point, and the centre is the middle of what we see in x and y.
    return {
        "name": name,
        "color": color_name(rgb_pixels),
        "center": [round(float(c), 4) for c in [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (max(lo[2], table_z) + hi[2]) / 2]],
        "size": [round(float(s), 4) for s in [hi[0] - lo[0], hi[1] - lo[1], hi[2] - max(lo[2], table_z)]],
        "top_z": round(float(hi[2]), 4),
        "bottom_z": round(float(max(lo[2], table_z)), 4),
        "n_pixels": int(len(pts)),
    }


def relations(objs, table_z):
    """Simple geometric rules. Distances in metres."""
    rels = []
    for a in objs:
        A = objs[a]
        # inside a container: centre within its rim (in x, y) and bottom below its rim
        for c in CONTAINERS:
            if c == a or c not in objs:
                continue
            C = objs[c]
            r = 0.5 * min(C["size"][0], C["size"][1])
            # within the rim in x, y, and its bottom no more than 2 cm above the rim (it may sit on something in the bowl)
            if np.linalg.norm(np.subtract(A["center"][:2], C["center"][:2])) < r and A["bottom_z"] < C["top_z"] + 0.02:
                rels.append((a, "inside", c))
        if any(r[0] == a and r[1] == "inside" for r in rels):
            continue
        # on another object: bottom touches its top and they overlap in x, y
        support = "table"
        for b in objs:
            if b == a or b in CONTAINERS:
                continue
            B = objs[b]
            overlap = all(abs(A["center"][i] - B["center"][i]) < 0.5 * (A["size"][i] + B["size"][i]) for i in (0, 1))
            if overlap and abs(A["bottom_z"] - B["top_z"]) < 0.015 and A["top_z"] > B["top_z"]:
                support = b
        if support == "table" and A["bottom_z"] - table_z > 0.02:
            support = None                                  # floating: probably held by the robot
        if support:
            rels.append((a, "on", support))
    names = sorted(objs)
    for i, a in enumerate(names):                           # near: centres within 12 cm
        for b in names[i + 1:]:
            if np.linalg.norm(np.subtract(objs[a]["center"][:2], objs[b]["center"][:2])) < 0.12:
                rels.append((a, "near", b))
    return rels


def perceive(model, data, renderer, calib):
    K = np.array(calib["K"])
    T_base_cam = np.array(calib["T_base_cam"])
    rgb, depth, seg = render(model, data, renderer)
    masks = object_masks(model, seg)

    table_pts = backproject(seg == model.geom("table").id, depth, K, T_base_cam)
    table_z = float(np.median(table_pts[:, 2]))            # height of the table top

    objs = {}
    for name, m in masks.items():
        if m.sum() < 30:                                    # too few pixels: not visible
            continue
        objs[name] = describe(name, backproject(m, depth, K, T_base_cam), rgb[m], table_z)
    rels = relations(objs, table_z)
    # The camera can't see the bottom of an object, so its lowest visible point is too high
    # (worst for round things like the egg). If we know what it sits on, its bottom is that surface.
    inside = {a: b for a, r, b in rels if r == "inside"}
    for a, r, b in sorted(rels, key=lambda x: x[1] != "on"):      # "on" first, so containers have their bottom set
        if r not in ("on", "inside"):
            continue
        if r == "on":
            bottom = table_z if b == "table" else objs[b]["top_z"]
        else:
            # inside a container: its floor (~1 cm), or the top of something else in it that it sits over
            bottom = objs[b]["bottom_z"] + 0.01
            for c, cont in inside.items():
                if c != a and cont == b and all(abs(objs[a]["center"][i] - objs[c]["center"][i])
                                                < 0.5 * (objs[a]["size"][i] + objs[c]["size"][i]) for i in (0, 1)) \
                        and objs[c]["top_z"] < objs[a]["top_z"]:
                    bottom = max(bottom, objs[c]["top_z"])
        o = objs[a]
        o["bottom_z"] = round(float(bottom), 4)
        o["size"][2] = round(o["top_z"] - bottom, 4)
        o["center"][2] = round((o["top_z"] + bottom) / 2, 4)
    graph = {"table_z": round(table_z, 4), "objects": list(objs.values()),
             "relations": [{"subject": a, "relation": r, "object": b} for a, r, b in rels]}
    return graph, rgb, masks


# ---------------------------------------------------------------- pictures
def supported_by(graph):
    """name -> (relation, what it sits on/in) for every object."""
    return {r["subject"]: (r["relation"], r["object"]) for r in graph["relations"] if r["relation"] in ("on", "inside")}


def draw_camera_view(rgb, masks, graph):
    vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    sup = supported_by(graph)
    for obj in graph["objects"]:
        m = masks[obj["name"]].astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (255, 255, 255), 2)
        v, u = np.nonzero(m)
        stacked = sup.get(obj["name"], ("on", "table"))[1] != "table"
        org = (int(u.max()) + 6, int(v.mean()) + 5) if stacked else (int(u.min()), int(v.min()) - 8)
        for color, width in [((0, 0, 0), 4), ((255, 255, 255), 1)]:      # white text with a dark outline
            cv2.putText(vis, obj["name"], org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, width)
    return vis


def draw_graph(graph, path):
    """Left: top-down map of where things are. Right: the scene graph itself (what sits on / in what)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    objs = {o["name"]: o for o in graph["objects"]}
    sup = supported_by(graph)
    swatch = {n: np.array(COLOR_NAMES[o["color"]]) / 255 for n, o in objs.items()}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1, 1.2]})

    # ---- left: map seen from above. Up the page = away from the robot (x); left = robot's left (+y).
    for n, o in objs.items():
        x, y = o["center"][:2]
        sx, sy = o["size"][:2]
        ax1.add_patch(plt.Rectangle((y - sy / 2, x - sx / 2), sy, sx, color=swatch[n], alpha=0.85, ec="k", lw=0.8))
        stacked = sup.get(n, ("on", "table"))[1] != "table"
        ax1.annotate(n, (y, x), xytext=(-28, 0) if stacked else (0, -22), textcoords="offset points",
                     ha="right" if stacked else "center", va="center", fontsize=9)
    ax1.plot(0, 0, "ks")
    ax1.annotate("robot base", (0, 0), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    ax1.set(xlim=(0.45, -0.45), ylim=(-0.05, 0.85), aspect="equal",
            xlabel="y (m): robot's left  ←      → robot's right", ylabel="x (m): away from the robot",
            title="Where things are (from above)")
    ax1.spines[["top", "right"]].set_visible(False)

    # ---- right: tree. Table at the bottom, things on it above, things on/in those above again.
    level = {}
    def depth(n):
        if n not in level:
            level[n] = 1 if sup.get(n, ("on", "table"))[1] == "table" else depth(sup[n][1]) + 1
        return level[n]
    for n in objs:
        depth(n)
    xpos = {}
    base = sorted([n for n in objs if level[n] == 1], key=lambda n: -objs[n]["center"][1])  # robot's left first
    for i, n in enumerate(base):
        xpos[n] = i
    for lv in range(2, max(level.values()) + 1):
        for n in [n for n in objs if level[n] == lv]:
            xpos[n] = xpos[sup[n][1]]
    xpos["table"] = (len(base) - 1) / 2
    level["table"] = 0

    def node(n, color):
        ax2.text(xpos[n], level[n], n, ha="center", va="center", fontsize=10,
                 bbox=dict(boxstyle="round,pad=0.4", fc=color, ec="k", lw=0.8))
    for n, (rel, parent) in sup.items():
        ax2.annotate("", (xpos[parent], level[parent] + 0.18), (xpos[n], level[n] - 0.18),
                     arrowprops=dict(arrowstyle="->", color="gray", lw=1.2))
        ax2.text((xpos[n] + xpos[parent]) / 2 + 0.08, (level[n] + level[parent]) / 2, rel,
                 fontsize=9, color="crimson", style="italic", va="center")
    node("table", (0.85, 0.7, 0.55))
    for n in objs:
        node(n, np.append(swatch[n], 0.85))
    ax2.set(xlim=(-0.7, len(base) - 0.3), ylim=(-0.5, max(level.values()) + 0.6),
            title="Scene graph (arrows: sits on / is inside)")
    ax2.axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-is", action="store_true", help="don't stack objects first")
    parser.add_argument("--no-window", action="store_true", help="don't open a picture window")
    args = parser.parse_args()

    calib = json.load(open(ROOT / "outputs" / "calib" / "camera_calibration.json"))
    model, data = load_scene()
    if not args.as_is:
        stack_demo(model, data)
    settle(model, data)

    with mujoco.Renderer(model, height=calib["height"], width=calib["width"]) as renderer:
        graph, rgb, masks = perceive(model, data, renderer, calib)

    # Check against the truth MuJoCo knows. Bodies are placed at their centres; for the bowl
    # the body sits at its base, so compare its x, y only.
    print(f"Table top height: {graph['table_z'] * 1000:.1f} mm (true 0.0 mm)\n")
    print(f"{'object':12s} {'colour':10s} {'seen at (x, y, z) m':24s} {'error mm':>8s}")
    errors = {}
    for o in graph["objects"]:
        true = data.body(o["name"]).xpos
        err = np.subtract(o["center"], true)
        if o["name"] == "bowl":
            err[2] = 0
        errors[o["name"]] = float(np.linalg.norm(err) * 1000)
        print(f"{o['name']:12s} {o['color']:10s} ({o['center'][0]:.3f}, {o['center'][1]:.3f}, {o['center'][2]:.3f})"
              f"   {errors[o['name']]:7.1f}")
    print("\nRelations:")
    for r in graph["relations"]:
        if r["relation"] != "near":
            print(f"  {r['subject']} --{r['relation']}--> {r['object']}")
    near = [f"{r['subject']}~{r['object']}" for r in graph["relations"] if r["relation"] == "near"]
    print(f"  near: {', '.join(near) if near else '(none)'}")

    graph["position_error_mm"] = {k: round(v, 1) for k, v in errors.items()}
    json.dump(graph, open(OUT / "scene_graph.json", "w"), indent=2)
    vis = draw_camera_view(rgb, masks, graph)
    cv2.imwrite(str(OUT / "camera_view.png"), vis)
    draw_graph(graph, OUT / "scene_graph.png")
    print(f"\nSaved scene_graph.json, camera_view.png, scene_graph.png in {OUT}")

    if not args.no_window:
        cv2.imshow("What the camera sees (press any key to close)", vis)
        cv2.imshow("Scene graph from above", cv2.imread(str(OUT / "scene_graph.png")))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
