"""Cartesian impedance controller for the torque-controlled Panda.

The hand behaves as if a spring (stiffness K) and a damper (D) connect it to a target pose:
    F   = K * (pose error) - D * (hand velocity - target velocity)   a 6D force/torque at the hand
    tau = J^T F + gravity/Coriolis torques + posture term
K is in N/m (position) and N*m/rad (rotation), so contact force is about K * (how far the hand is blocked).
"""
import mujoco
import numpy as np

ARM_TORQUE_LIMIT = np.array([87, 87, 87, 87, 12, 12, 12], dtype=float)


def rotation_error(R_target, R):
    """3-vector (axis * angle, world frame) that rotates R onto R_target."""
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (R_target @ R.T).ravel())
    err = np.zeros(3)
    mujoco.mju_quat2Vel(err, quat, 1.0)
    return err


class CartesianImpedance:
    def __init__(self, model, site="ee_site", k_pos=600.0, k_rot=30.0, damping_ratio=1.0,
                 k_posture=10.0, q_posture=None):
        self.model = model
        self.site_id = model.site(site).id
        self.damping_ratio = damping_ratio
        self.k_posture = k_posture
        self.q_posture = q_posture                 # preferred joint angles for the 7th "spare" joint freedom
        self.set_stiffness(k_pos, k_rot)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        self._M = np.zeros((model.nv, model.nv))

    def set_stiffness(self, k_pos, k_rot=None):
        k_rot = self.K[3] if k_rot is None else k_rot
        self.K = np.array([k_pos] * 3 + [k_rot] * 3, dtype=float)

    def hand_pose(self, data):
        return data.site_xpos[self.site_id].copy(), data.site_xmat[self.site_id].reshape(3, 3).copy()

    def compute(self, data, pos_target, R_target, vel_target=None):
        """Return the 7 arm torques. vel_target (3,) = how fast the target is moving (optional, reduces lag). Also stores the last 6D error and hand force in self.info."""
        m, sid = self.model, self.site_id
        mujoco.mj_jacSite(m, data, self._jacp, self._jacr, sid)
        J = np.vstack([self._jacp, self._jacr])[:, :7]          # 6 x 7, arm joints only
        qd = data.qvel[:7]

        # 1. Pose error and hand velocity
        pos, R = self.hand_pose(data)
        e = np.concatenate([pos_target - pos, rotation_error(R_target, R)])
        v = J @ qd
        if vel_target is not None:
            v = v - np.concatenate([vel_target, np.zeros(3)])     # damp the speed DIFFERENCE, not the speed

        # 2. Damping: pick D so each direction is critically damped, using the arm's effective mass
        #    as seen at the hand (Lambda = (J M^-1 J^T)^-1).
        mujoco.mj_fullM(m, data, self._M)
        M = self._M[:7, :7]
        Minv = np.linalg.inv(M)
        Lambda = np.linalg.inv(J @ Minv @ J.T + 1e-4 * np.eye(6))
        D = 2 * self.damping_ratio * np.sqrt(self.K * np.clip(np.diag(Lambda), 1e-3, None))

        # 3. Spring + damper force at the hand, mapped to joint torques
        F = self.K * e - D * v
        tau = J.T @ F

        # 4. Posture: a weak spring on the joints, only in directions that don't move the hand
        #    (the Panda has 7 joints but the hand pose only needs 6).
        if self.q_posture is not None:
            Jbar = Minv @ J.T @ Lambda                                 # hand-motion "inverse" weighted by mass
            N = np.eye(7) - J.T @ Jbar.T                               # null-space projector
            tau_posture = self.k_posture * (self.q_posture - data.qpos[:7]) - 2 * np.sqrt(self.k_posture) * qd
            tau += N @ tau_posture

        # 5. Cancel gravity and Coriolis, then respect the motor limits
        tau += data.qfrc_bias[:7]
        self.info = {"error": e, "force": F}
        return np.clip(tau, -ARM_TORQUE_LIMIT, ARM_TORQUE_LIMIT)


class JointImpedance:
    """Same spring idea, but per joint: tau = Kq (q_target - q) - Dq qdot + gravity."""

    def __init__(self, k=(300, 300, 300, 300, 100, 100, 50), damping_ratio=1.0):
        self.k = np.asarray(k, dtype=float)
        self.d = 2 * damping_ratio * np.sqrt(self.k)

    def compute(self, data, q_target):
        tau = self.k * (q_target - data.qpos[:7]) - self.d * data.qvel[:7] + data.qfrc_bias[:7]
        return np.clip(tau, -ARM_TORQUE_LIMIT, ARM_TORQUE_LIMIT)


def contact_force_on(model, data, geom_name):
    """Total normal contact force (N) that the robot puts on one geom (e.g. the table)."""
    gid = model.geom(geom_name).id
    robot_bodies = {model.body(n).id for n in
                    ["hand", "left_finger", "right_finger", "link7", "link6", "link5"]}
    total = 0.0
    f6 = np.zeros(6)
    for i in range(data.ncon):
        con = data.contact[i]
        other = con.geom2 if con.geom1 == gid else con.geom1 if con.geom2 == gid else None
        if other is None or model.geom_bodyid[other] not in robot_bodies:
            continue
        mujoco.mj_contactForce(model, data, i, f6)
        total += abs(f6[0])                                         # normal component
    return total
