"""Phase 1: camera-to-world calibration (eye-to-hand).

The camera is fixed in the world. An AprilTag is fixed on the robot hand.
We move the arm to N poses. At each pose we know:
  - where the hand is in the robot base frame (from the robot's joint angles)
  - where the tag is in the camera frame (from detecting the tag in the image)
From these pairs we solve for the camera pose in the base frame,
then compare with the true camera pose that MuJoCo knows.

Run from the project folder:  python scripts/calibrate_camera.py
         (add --fast to skip the windows and just print the result)
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import mujoco
import mujoco.viewer
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "calib"
OUT.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--fast", action="store_true", help="no windows, just compute")
SHOW = not parser.parse_args().fast

N_POSES = 100          # poses we keep
PIXEL_NOISE = 0.5     # std of noise added to detected corners, in pixels (real cameras are not perfect)
W, H = 1280, 720
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- small helpers
def make_T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T

def inv(T):
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)

def rot_log(R):
    """Rotation matrix -> axis * angle (3-vector)."""
    v, _ = cv2.Rodrigues(R)
    return v.ravel()

def rot_err_deg(R1, R2):
    c = (np.trace(R1.T @ R2) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))

def quat_z_to(n):
    """Quaternion (w, x, y, z) that turns the z-axis into direction n."""
    z = np.array([0.0, 0.0, 1.0])
    n = n / np.linalg.norm(n)
    axis = np.cross(z, n)
    s, c = np.linalg.norm(axis), z @ n
    if s < 1e-9:
        return np.array([1.0, 0, 0, 0]) if c > 0 else np.array([0.0, 1, 0, 0])
    angle = np.arctan2(s, c)
    axis /= s
    return np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])

# ---------------------------------------------------------------- 1. make the tag image
TAG_ID = 0
BITS = 8                 # AprilTag 36h11 = 6x6 data bits + 1 black border bit on each side
PX_PER_BIT = 100
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
tag = cv2.aruco.generateImageMarker(aruco_dict, TAG_ID, BITS * PX_PER_BIT)
tag = cv2.copyMakeBorder(tag, PX_PER_BIT, PX_PER_BIT, PX_PER_BIT, PX_PER_BIT,
                         cv2.BORDER_CONSTANT, value=255)          # white margin around the tag
tag_png = OUT / "tag36h11_0.png"
cv2.imwrite(str(tag_png), cv2.cvtColor(tag, cv2.COLOR_GRAY2RGB))

PLATE_HALF = 0.05                                   # plate face is 10 cm x 10 cm
TAG_SIZE = 2 * PLATE_HALF * BITS / (BITS + 2)       # black square edge = 8 cm

# ---------------------------------------------------------------- 2. add the tag plate to the hand
spec = mujoco.MjSpec.from_file(str(ROOT / "models" / "tabletop.xml"))
spec.add_texture(name="tag_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(tag_png))
mat = spec.add_material(name="tag_mat")
mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tag_tex"

# The hand is wide along its y-axis (the fingers open along y) and narrow along x,
# so the plate sits 7 cm out along the hand's +x side, facing outward.
spec.body("hand").add_geom(
    name="tag_plate", type=mujoco.mjtGeom.mjGEOM_BOX,
    size=[PLATE_HALF, PLATE_HALF, 0.002],
    pos=[0.07, 0, 0.03],
    quat=quat_z_to(np.array([1.0, 0, 0])),
    material="tag_mat", contype=0, conaffinity=0, mass=0.0001,   # visual only, no collisions
)
model = spec.compile()
data = mujoco.MjData(model)

# ---------------------------------------------------------------- 3. camera intrinsics (from the field of view)
cam_id = model.cam("front_cam").id
fy = 0.5 * H / np.tan(np.radians(model.cam_fovy[cam_id]) / 2)
K = np.array([[fy, 0, W / 2], [0, fy, H / 2], [0, 0, 1]])
dist = np.zeros(5)

# ---------------------------------------------------------------- 4. collect poses
params = cv2.aruco.DetectorParameters()
params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX   # sub-pixel corners
detector = cv2.aruco.ArucoDetector(aruco_dict, params)
s = TAG_SIZE / 2
tag_corners_3d = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64)

def ik(model, data, q0, pos_target, R_target, iters=300):
    """Damped least squares IK on the 'hand' body (position + orientation). Returns 9 qpos values."""
    q = q0.copy()
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    bid = model.body("hand").id
    for _ in range(iters):
        data.qpos[:9] = q
        mujoco.mj_forward(model, data)
        e_pos = pos_target - data.body("hand").xpos
        R = data.body("hand").xmat.reshape(3, 3)
        e_rot = rot_log(R_target @ R.T)
        e = np.concatenate([e_pos, e_rot])
        if np.linalg.norm(e) < 1e-5:
            break
        mujoco.mj_jacBody(model, data, jacp, jacr, bid)
        J = np.vstack([jacp, jacr])[:, :7]
        q[:7] += J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        q[:7] = np.clip(q[:7], model.jnt_range[:7, 0], model.jnt_range[:7, 1])
    return q

# Nominal calibration pose: hand 40 cm above the table, gripper pointing down,
# turned so the plate's face (hand +x) points toward the camera.
q_home = model.key_qpos[model.key("home").id][:9].copy()
data.qpos[:9] = q_home
mujoco.mj_forward(model, data)
cam_dir = data.cam("front_cam").xpos - np.array([0.5, 0, 0.4])
yaw = np.arctan2(cam_dir[1], cam_dir[0])
down = np.diag([1.0, -1.0, -1.0])                                  # hand z pointing down
Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
q_nominal = ik(model, data, q_home, np.array([0.5, 0, 0.4]), Rz @ down)
lo, hi = model.jnt_range[:7, 0], model.jnt_range[:7, 1]
T_base_grip, T_cam_tag, used_q, corners_px = [], [], [], []

def check_pose(img):
    """Detect the tag. Returns (corners, rvec, tvec) or a string saying why the pose was skipped."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or TAG_ID not in ids.ravel():
        return "tag not found"
    c = corners[list(ids.ravel()).index(TAG_ID)].reshape(4, 2).astype(np.float64)
    c += rng.normal(0, PIXEL_NOISE, c.shape)
    ok, rvec, tvec = cv2.solvePnP(tag_corners_3d, c, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return "pose solve failed"
    proj, _ = cv2.projectPoints(tag_corners_3d, rvec, tvec, K, dist)
    if np.abs(proj.reshape(4, 2) - c).max() > 2.0:
        return "bad corners"                                   # corners don't fit a flat square
    R_ct = cv2.Rodrigues(rvec)[0]
    if R_ct[:, 2] @ (-tvec.ravel() / np.linalg.norm(tvec)) < np.cos(np.radians(60)):
        return "tag too edge-on"                               # seen at > 60 deg: unreliable
    return c, rvec, tvec

def draw(img, result, kept, tries):
    vis = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if isinstance(result, str):
        label, color = f"try {tries}: SKIPPED ({result})", (0, 0, 255)
    else:
        c, rvec, tvec = result
        cv2.aruco.drawDetectedMarkers(vis, [c.reshape(1, 4, 2).astype(np.float32)])
        cv2.drawFrameAxes(vis, K, dist, rvec, tvec, TAG_SIZE)
        label, color = f"try {tries}: KEPT pose {kept}/{N_POSES}", (0, 160, 0)
    cv2.putText(vis, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    return vis

viewer = mujoco.viewer.launch_passive(model, data) if SHOW else None
video = cv2.VideoWriter(str(OUT / "calibration_camera_view.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 2, (W, H))
q_prev = q_nominal.copy()

with mujoco.Renderer(model, height=H, width=W) as renderer:
    tries = 0
    while len(T_base_grip) < N_POSES and tries < 500:
        tries += 1
        q = q_nominal.copy()
        q[:7] += rng.uniform(-0.5, 0.5, 7)            # wide spread of hand angles makes the solve accurate
        q[:7] = np.clip(q[:7], lo, hi)

        if SHOW:                                       # glide the arm to the new pose so you can watch it move
            for a in np.linspace(0, 1, 40):
                data.qpos[:9] = (1 - a) * q_prev + a * q
                mujoco.mj_forward(model, data)
                viewer.sync()
                time.sleep(0.01)
        data.qpos[:9] = q
        mujoco.mj_forward(model, data)                 # place the arm (no dynamics needed to collect poses)
        q_prev = q

        renderer.update_scene(data, camera="front_cam")
        img = renderer.render()
        result = check_pose(img)

        if not isinstance(result, str):
            c, rvec, tvec = result
            T_world_base = make_T(data.body("link0").xmat.reshape(3, 3), data.body("link0").xpos)
            T_world_hand = make_T(data.body("hand").xmat.reshape(3, 3), data.body("hand").xpos)
            T_base_grip.append(inv(T_world_base) @ T_world_hand)   # hand pose in the robot base frame
            T_cam_tag.append(make_T(cv2.Rodrigues(rvec)[0], tvec.ravel()))
            used_q.append(q[:7].tolist())
            corners_px.append(c)

        vis = draw(img, result, len(T_base_grip), tries)
        video.write(vis)
        if len(T_base_grip) <= 3 and not isinstance(result, str):
            cv2.imwrite(str(OUT / f"pose_{len(T_base_grip):02d}.png"), vis)
        if SHOW:
            cv2.imshow("front_cam: what the camera sees", vis)
            cv2.waitKey(400)
video.release()

n = len(T_base_grip)
print(f"Collected {n} poses (tried {tries})")
assert n >= 3, "Too few detections; check the tag is visible in outputs/calib/pose_*.png"

# ---------------------------------------------------------------- 5. solve  A X = X B  (Park & Martin)
# Unknown X = camera pose in the base frame. For every pair of poses (i, j):
#   A = T_base_grip[j] @ inv(T_base_grip[i])     (how the hand moved, seen from the base)
#   B = T_cam_tag[j]  @ inv(T_cam_tag[i])        (how the tag moved, seen from the camera)
A_list, B_list = [], []
for i in range(n):
    for j in range(i + 1, n):
        A_list.append(T_base_grip[j] @ inv(T_base_grip[i]))
        B_list.append(T_cam_tag[j] @ inv(T_cam_tag[i]))

M = sum(np.outer(rot_log(B[:3, :3]), rot_log(A[:3, :3])) for A, B in zip(A_list, B_list))
U, S, Vt = np.linalg.svd(M.T @ M)
R_X = U @ np.diag(1 / np.sqrt(S)) @ Vt @ M.T                 # (M^T M)^(-1/2) M^T
C = np.vstack([A[:3, :3] - np.eye(3) for A in A_list])
d = np.concatenate([R_X @ B[:3, 3] - A[:3, 3] for A, B in zip(A_list, B_list)])
t_X = np.linalg.lstsq(C, d, rcond=None)[0]
T_base_cam_est = make_T(R_X, t_X)

# ---------------------------------------------------------------- 5b. refine on pixel error
# Unknowns: X = camera pose in base frame, Y = tag pose in hand frame (12 numbers).
# For each pose i the tag corners should land at:  project( inv(X) @ T_base_grip[i] @ Y @ corner ).
# Start from the closed-form answer and Y implied by it, then shrink the pixel error.
Y0 = inv(T_base_grip[0]) @ T_base_cam_est @ T_cam_tag[0]

def to_vec(T):
    return np.concatenate([rot_log(T[:3, :3]), T[:3, 3]])

def from_vec(v):
    return make_T(cv2.Rodrigues(v[:3])[0], v[3:])

def residuals(v):
    X, Y = from_vec(v[:6]), from_vec(v[6:])
    res = []
    for Tbg, c in zip(T_base_grip, corners_px):
        T_ct = inv(X) @ Tbg @ Y
        proj, _ = cv2.projectPoints(tag_corners_3d, cv2.Rodrigues(T_ct[:3, :3])[0], T_ct[:3, 3], K, dist)
        res.append((proj.reshape(4, 2) - c).ravel())
    return np.concatenate(res)

sol = least_squares(residuals, np.concatenate([to_vec(T_base_cam_est), to_vec(Y0)]), loss="huber", f_scale=1.0)
T_base_cam_closed = T_base_cam_est
T_base_cam_est = from_vec(sol.x[:6])
rms_px = np.sqrt(np.mean(sol.fun ** 2))

# ---------------------------------------------------------------- 6. compare with the true camera pose
T_world_base = make_T(data.body("link0").xmat.reshape(3, 3), data.body("link0").xpos)
R_mj = data.cam(cam_id).xmat.reshape(3, 3)
R_cv = R_mj @ np.diag([1, -1, -1])                 # MuJoCo camera looks down -z with y up; OpenCV looks down +z with y down
T_base_cam_true = inv(T_world_base) @ make_T(R_cv, data.cam(cam_id).xpos)

t_err_mm = 1000 * np.linalg.norm(T_base_cam_est[:3, 3] - T_base_cam_true[:3, 3])
r_err = rot_err_deg(T_base_cam_est[:3, :3], T_base_cam_true[:3, :3])

print(f"Camera position error: {t_err_mm:.2f} mm")
print(f"Camera rotation error: {r_err:.3f} deg")
print("Estimated camera position in base frame (m):", np.round(T_base_cam_est[:3, 3], 4))
print("True camera position in base frame (m):     ", np.round(T_base_cam_true[:3, 3], 4))

json.dump({
    "T_base_cam": T_base_cam_est.tolist(),
    "K": K.tolist(), "width": W, "height": H,
    "position_error_mm": t_err_mm, "rms_pixel_error": rms_px, "rotation_error_deg": r_err,
    "pixel_noise_px": PIXEL_NOISE, "n_poses": n, "joint_angles": used_q,
}, open(OUT / "camera_calibration.json", "w"), indent=2)
print("Saved", OUT / "camera_calibration.json")
print("Saved", OUT / "calibration_camera_view.mp4")

if SHOW:
    # Draw the true camera (green) and the estimated camera (red) in the 3D viewer:
    # a ball at its position and an arrow along its viewing direction.
    T_world_cam_true = T_world_base @ T_base_cam_true
    T_world_cam_est = T_world_base @ T_base_cam_est
    with viewer.lock():
        viewer.user_scn.ngeom = 0
        for T, rgba in [(T_world_cam_true, [0, 1, 0, 0.6]), (T_world_cam_est, [1, 0, 0, 0.6])]:
            pos, look = T[:3, 3], T[:3, 2]             # OpenCV camera looks along its +z
            g = viewer.user_scn.geoms[viewer.user_scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.04, 0, 0]), pos,
                                np.eye(3).ravel(), np.array(rgba, dtype=np.float32))
            viewer.user_scn.ngeom += 1
            g = viewer.user_scn.geoms[viewer.user_scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                                np.eye(3).ravel(), np.array(rgba, dtype=np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.01, pos, pos + 0.4 * look)
            viewer.user_scn.ngeom += 1
    print("Viewer: green = true camera, red = estimated camera (they should overlap).")
    print("Close the viewer window to finish.")
    cv2.destroyAllWindows()
    while viewer.is_running():
        viewer.sync()
        time.sleep(0.05)