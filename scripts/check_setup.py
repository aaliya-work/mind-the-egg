"""Setup check: loads the scene, holds the arm with gravity compensation,
reads the wrist sensor, and saves RGB / depth / segmentation images.

Run from the project folder:  python scripts/check_setup.py
"""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "tabletop.xml"))
data = mujoco.MjData(model)

# Start at the "home" pose. The keyframe holds the arm + gripper; objects keep their XML poses.
key = model.key("home").id
nq_robot = 9  # 7 arm joints + 2 finger joints come first in qpos
data.qpos[:nq_robot] = model.key_qpos[key][:nq_robot]
data.ctrl[:] = model.key_ctrl[key]
mujoco.mj_forward(model, data)

q_start = data.qpos[:7].copy()
ee_start = data.site("ee_site").xpos.copy()

# 1. Gravity compensation only: torque = qfrc_bias (gravity + Coriolis). The arm should float.
for _ in range(int(2.0 / model.opt.timestep)):  # 2 seconds
    data.ctrl[:7] = data.qfrc_bias[:7]
    mujoco.mj_step(model, data)

drift_joint = np.abs(data.qpos[:7] - q_start).max()
drift_ee = np.linalg.norm(data.site("ee_site").xpos - ee_start)
print(f"Max joint drift after 2 s: {drift_joint:.5f} rad")
print(f"End-effector drift after 2 s: {drift_ee * 1000:.2f} mm")
print("Wrist force (N):", np.round(data.sensor("wrist_force").data, 2))
print("Wrist torque (N*m):", np.round(data.sensor("wrist_torque").data, 3))

# 2. Render RGB, depth, and segmentation from the front camera.
W, H = 640, 480
with mujoco.Renderer(model, height=H, width=W) as r:
    r.update_scene(data, camera="front_cam")
    rgb = r.render()

    r.enable_depth_rendering()
    r.update_scene(data, camera="front_cam")
    depth = r.render()  # metres
    r.disable_depth_rendering()

    r.enable_segmentation_rendering()
    r.update_scene(data, camera="front_cam")
    seg = r.render()[..., 0]  # geom id per pixel (-1 = background)
    r.disable_segmentation_rendering()

Image.fromarray(rgb).save(OUT / "rgb.png")
d = np.clip((depth - depth.min()) / (np.percentile(depth, 99) - depth.min()), 0, 1)
Image.fromarray((255 * (1 - d)).astype(np.uint8)).save(OUT / "depth.png")
rng = np.random.default_rng(0)
colors = rng.integers(0, 255, size=(model.ngeom + 1, 3), dtype=np.uint8)
Image.fromarray(colors[seg + 1]).save(OUT / "seg.png")

names = sorted({model.geom(i).name for i in np.unique(seg) if i >= 0 and model.geom(i).name})
print(f"Depth range: {depth.min():.2f} to {depth.max():.2f} m")
print("Named geoms seen by the camera:", names)
print("Saved images to", OUT)
