"""The egg can break: if the robot pushes on it harder than BREAK_FORCE, it turns yolk-yellow and stays broken."""
import mujoco
import numpy as np

BREAK_FORCE = 39.0                               # N. Average of 5 flat-plate tests with the egg on its side (32-45 N). See egg report.
YOLK = np.array([1.0, 0.75, 0.1, 1.0])


class Egg:
    def __init__(self, model, name="egg"):
        self.model = model
        self.geom = model.geom(name).id
        self.color = model.geom_rgba[self.geom].copy()
        self.robot_bodies = {model.body(n).id for n in ["hand", "left_finger", "right_finger", "link7"]}
        self.broken = False
        self.peak = 0.0                          # highest squeeze on the egg so far (N)

    def robot_force(self, data):
        """Total contact force (N) from the robot on the egg right now."""
        total, f6 = 0.0, np.zeros(6)
        for i in range(data.ncon):
            c = data.contact[i]
            other = c.geom2 if c.geom1 == self.geom else c.geom1 if c.geom2 == self.geom else None
            if other is not None and self.model.geom_bodyid[other] in self.robot_bodies:
                mujoco.mj_contactForce(self.model, data, i, f6)
                total += abs(f6[0])
        return total

    def load(self, data):
        """How hard the egg is being squeezed, compared like a plate test (force per side, not summed):
        the largest of: each finger, the hand, and what holds the egg up from below (minus its weight)."""
        m = self.model
        per_body, support, f6 = {}, 0.0, np.zeros(6)
        for i in range(data.ncon):
            c = data.contact[i]
            other = c.geom2 if c.geom1 == self.geom else c.geom1 if c.geom2 == self.geom else None
            if other is None:
                continue
            mujoco.mj_contactForce(m, data, i, f6)
            b = m.geom_bodyid[other]
            if b in self.robot_bodies:
                per_body[b] = per_body.get(b, 0.0) + abs(f6[0])
            else:
                support += abs(f6[0])
        weight = m.body_mass[m.geom_bodyid[self.geom]] * 9.81
        return max([support - weight] + list(per_body.values()))

    def update(self, data):
        """Call every step. Returns the current squeeze on the egg (see load)."""
        f = self.load(data)
        self.peak = max(self.peak, f)
        if f > BREAK_FORCE and not self.broken:
            self.broken = True
            self.model.geom_rgba[self.geom] = YOLK
        return f

    def reset(self):
        self.broken, self.peak = False, 0.0
        self.model.geom_rgba[self.geom] = self.color
