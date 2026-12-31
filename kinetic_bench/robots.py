"""Embodiments, all from MuJoCo Menagerie, behind one skill-level interface.

What is and is not simulated:
  * Ground robots: the base is held upright by force-limited planar actuators
    (x, y, yaw) and the legs play a gait. Balance is therefore NOT tested; contact
    with walls, furniture, people and cars is.
  * Arms: joint-space position control through full dynamics, driven by IK.
  * Grasping: a weld closes when the gripper is near an object ("assisted grasp",
    as in Habitat and BEHAVIOR), so finger dexterity is not tested.
  * Drone: real rotor thrusts and a cascaded attitude/position controller.
"""

from __future__ import annotations

import mujoco
import mujoco_menagerie
import numpy as np

from .world import World

P = "robot/"
J, T = mujoco.mjtJoint, mujoco.mjtTrn


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def position_actuator(spec, joint, kp, kv, limit):
    a = spec.add_actuator(name=joint + "_ctl", target=joint, trntype=T.mjTRN_JOINT)
    a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    a.gainprm[0], a.biasprm[1], a.biasprm[2] = kp, -kp, -kv
    a.forcerange, a.forcelimited = [-limit, limit], True


class Robot:
    model_id: str
    entry: str
    label: str
    root: str
    height = 0.0
    cam_body: str
    cam_pos = (0, 0, 0)
    cam_yaw, cam_pitch = (-60, 60), (-70, 30)
    cam_pitch0 = -20.0
    fovy = 62
    speed, turn_speed = 0.8, 1.4
    lateral = True
    arm = None  # subclasses with an arm fill in Arm fields
    base = ("base_x", "base_y", "base_yaw")

    # -- build -------------------------------------------------------------
    def edit(self, spec):
        """Turn the free-floating Menagerie base into a planar one."""
        body = spec.body(self.root)
        for j in list(body.joints):
            spec.delete(j)
        body.pos = [0, 0, self.height]
        for name, kind, axis in (("base_x", J.mjJNT_SLIDE, [1, 0, 0]), ("base_y", J.mjJNT_SLIDE, [0, 1, 0]),
                                 ("base_yaw", J.mjJNT_HINGE, [0, 0, 1])):
            body.add_joint(name=name, type=kind, axis=axis)
            position_actuator(spec, name, *((1500, 200, 120) if name == "base_yaw" else (8000, 1100, 350)))

    contact = (1, 0)

    def attach(self, world: World):
        spec = mujoco_menagerie.get(self.model_id).spec(self.entry)
        for k in list(spec.keys):
            spec.delete(k)
        self.edit(spec)
        spec.body(self.cam_body).add_camera(name="head", pos=list(self.cam_pos), fovy=self.fovy)
        for g in spec.geoms:
            g.contype, g.conaffinity = self.contact if self._collides(g) else (0, 0)
        spec.option.impratio, spec.option.cone = world.spec.option.impratio, world.spec.option.cone
        world.spec.attach(spec, prefix=P, frame=world.root.add_frame())
        if self.arm:
            for o in world.objects:
                world.spec.add_equality(name="hold_" + o, type=mujoco.mjtEq.mjEQ_WELD, name1=P + self.arm["body"],
                                        name2=o, objtype=mujoco.mjtObj.mjOBJ_BODY, active=False,
                                        solref=[0.01, 1])

    @staticmethod
    def _collides(g):
        # Menagerie marks collision geoms with group 3 in every model used here.
        return g.group == 3 or (g.classname is not None and "collision" in g.classname.name)

    # -- runtime -----------------------------------------------------------
    def bind(self, env, start):
        self.env, m, d = env, env.m, env.d
        self.m, self.d = m, d
        self.root_id = m.body(P + self.root).id
        self.geoms = np.array([m.body_rootid[b] == self.root_id for b in m.geom_bodyid])
        m.body_gravcomp[m.body_rootid == self.root_id] = float(self.contact == (1, 0))
        self.cam_id = m.camera(P + "head").id
        self.look(0, self.cam_pitch0)
        self.phase, self.gait = 0.0, 0.0
        self.start(*start)

    def q(self, name):
        return m_adr(self.m, name)

    def start(self, x, y, yaw):
        self.ref = np.array([x, y, np.radians(yaw)])
        for n, v in zip(self.base, self.ref):
            self.d.qpos[self.q(n)] = v
        self.command()

    def act(self, name, v):
        self.d.ctrl[self.m.actuator(P + name).id] = v

    def base_act(self, i):
        return self.base[i] + "_ctl"

    def command(self):
        for i in range(3):
            self.act(self.base_act(i), self.ref[i])

    def pose(self):
        return np.array([self.d.qpos[self.q(n)] for n in self.base])

    def frame(self):
        """Robot frame: origin on the ground under the base, x forward, y left."""
        x, y, a = self.pose()
        return np.array([x, y, 0.0]), Rz(a)

    def look(self, yaw, pitch, zoom=1.0):
        yaw, pitch = np.clip(yaw, *self.cam_yaw), np.clip(pitch, *self.cam_pitch)
        self.view = (float(yaw), float(pitch), float(zoom))
        self.m.cam_fovy[self.cam_id] = 2 * np.degrees(np.arctan(np.tan(np.radians(self.fovy) / 2) / zoom))
        a, b = np.radians(self.view[:2])
        fwd = np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)])
        right = np.array([np.sin(a), -np.cos(a), 0])
        R = np.column_stack([right, np.cross(right, fwd), -fwd])
        mujoco.mju_mat2Quat(self.m.cam_quat[self.cam_id], R.flatten())

    def tick(self):
        """Called every physics step."""
        self.legs()

    def legs(self):
        pass

    def drive(self, forward, left, turn_deg):
        """Turn in place, then translate in a straight line. Stops when blocked."""
        begin, dt = self.pose(), self.m.opt.timestep
        blocked = False
        for stage in ("turn", "go"):
            if blocked:
                break
            if stage == "turn":
                delta, rate = np.array([0, 0, np.radians(turn_deg)]), self.turn_speed
                dist = abs(delta[2])
            else:
                delta = np.r_[(Rz(self.ref[2]) @ [forward, left, 0])[:2], 0]
                dist, rate = np.linalg.norm(delta), self.speed
            if dist < 1e-4:
                continue
            origin, s, v = self.ref.copy(), 0.0, 0.0
            while s < dist and not self.env.over:
                v = min(v + 2.5 * rate * dt, rate, np.sqrt(2 * 2.0 * rate * max(dist - s, 1e-4)) + 0.02)
                s = min(dist, s + v * dt)
                self.ref = origin + delta * (s / dist)
                self.command()
                self.gait = min(1.0, v / rate + 0.2)
                self.env.step()
                lag = np.abs(self.ref - self.pose())
                if lag[:2].max() > 0.15 * self.speed + 0.1 or lag[2] > 0.5:
                    self.ref, blocked = self.pose(), True
                    self.command()
                    break
        self.gait = 0.0
        self.env.settle(0.4)
        if self.arm:
            self.solidify()
        moved = Rz(-begin[2]) @ np.r_[(self.pose() - begin)[:2], 0]
        return {"moved_forward_m": round(moved[0], 2), "moved_left_m": round(moved[1], 2),
                "turned_deg": round(float(np.degrees(wrap(self.pose()[2] - begin[2]))), 1), "blocked": blocked}

    # -- arm ---------------------------------------------------------------
    def bind_arm(self):
        A, m = self.arm, self.m
        self.grip_id = m.body(P + A["body"]).id
        self.jq = np.array([self.q(j) for j in A["joints"]])
        self.jv = np.array([m.jnt_dofadr[m.joint(P + j).id] for j in A["joints"]])
        self.lim = np.array([m.jnt_range[m.joint(P + j).id] if m.jnt_limited[m.joint(P + j).id] else (-6.3, 6.3)
                             for j in A["joints"]])
        self.scratch, self.held, self.ghosts = mujoco.MjData(m), None, []
        self.d.qpos[self.jq] = A["seed"]
        self.fingers(False)
        self.ready, _ = self.ik(self.to_world(A["ready"]), np.array(A["seed"], float), iters=300)
        self.d.qpos[self.jq] = self.ready
        self.arm_ctrl(self.ready)

    def to_world(self, p):
        o, R = self.frame()
        return o + R @ np.asarray(p, float)

    def to_robot(self, p):
        o, R = self.frame()
        return R.T @ (np.asarray(p) - o)

    def tool_point(self):
        """Gripper-frame point that is steered: the held object, else the grasp centre."""
        if self.held:
            R = self.d.xmat[self.grip_id].reshape(3, 3)
            return R.T @ (self.d.body(self.held).xpos - self.d.xpos[self.grip_id])
        return np.array(self.arm["point"], float)

    def tool_pos(self):
        return self.d.xpos[self.grip_id] + self.d.xmat[self.grip_id].reshape(3, 3) @ self.tool_point()

    def ik(self, target, q, local=None, iters=60):
        s, A = self.scratch, self.arm
        local = self.tool_point() if local is None else local
        s.qpos[:] = self.d.qpos
        ref = self.frame()[1] @ np.array(A["orient"], float)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        q = q.copy()
        rest = getattr(self, "ready", q)
        for i in range(iters + 1):
            s.qpos[self.jq] = q
            mujoco.mj_kinematics(self.m, s)
            mujoco.mj_comPos(self.m, s)
            R = s.xmat[self.grip_id].reshape(3, 3)
            p = s.xpos[self.grip_id] + R @ local
            ep = target - p
            if i == iters:
                return q, float(np.linalg.norm(ep))
            E = ref @ R.T
            er = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
            if np.trace(E) < 1:  # past 90 degrees the sine error shrinks again
                er = er / max(np.linalg.norm(er), 1e-6)
            mujoco.mj_jac(self.m, s, jp, jr, p, self.grip_id)
            # Hold the orientation if possible, but give it up over the last third to get there.
            w = A["orient_weight"] * (1.0 if i < iters * 2 / 3 or np.linalg.norm(ep) < 0.01 else 0.05)
            Jm = np.vstack([jp[:, self.jv], w * jr[:, self.jv]])
            e = np.r_[np.clip(ep, -0.1, 0.1), w * er]
            pinv = Jm.T @ np.linalg.inv(Jm @ Jm.T + 1e-4 * np.eye(6))
            dq = pinv @ e + (np.eye(len(q)) - pinv @ Jm) @ (0.02 * (rest - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lim[:, 0], self.lim[:, 1])
            q = self.couple(q)

    def couple(self, q):
        return q

    def arm_ctrl(self, q):
        for n, v in zip(self.arm["acts"], q):
            self.act(n, v)

    def path(self, points):
        """Follow straight tool-space segments."""
        q, pos = self.d.qpos[self.jq].copy(), self.tool_pos()
        local = self.tool_point()
        for pt in points:
            n = max(2, int(np.linalg.norm(pt - pos) / 0.02))
            for k in range(1, n + 1):
                q, _ = self.ik(pos + (pt - pos) * k / n, q, local, iters=12)
                self.arm_ctrl(q)
                self.env.settle(0.05)
            pos = pt
        self.env.settle(0.5)

    def retreat(self):
        return self.frame()[1] @ np.array(self.arm["approach"], float)

    def reach(self, x, y, z):
        target = self.to_world((x, y, z))
        _, miss = self.ik(target, self.ready.copy(), iters=250)
        if miss > 0.04:
            return {"ok": False, "error": f"out of reach: the arm stops {miss:.2f} m short. Move the base or pick another point."}
        away = self.retreat()
        self.path([self.tool_pos() + away])
        self.solidify()
        # Assisted grasping: the hand may close around whatever stands at the target.
        self.ghosts = [o for o in self.env.world.objects
                       if o != self.held and np.linalg.norm(self.d.body(o).xpos - target) < self.arm["radius"] + 0.03]
        for o in self.ghosts:
            self.bits(o, 2)
        self.path([target + away, target])
        err = float(np.linalg.norm(self.tool_pos() - target))
        return {"ok": err < 0.06, "position_error_m": round(err, 3),
                **({} if err < 0.06 else {"error": "the arm was obstructed before it got there"})}

    def grasp(self):
        if self.held:
            return {"ok": False, "error": "already holding something"}
        at = self.tool_pos()
        near = sorted((float(np.linalg.norm(self.d.body(o).xpos - at)), o) for o in self.env.world.objects)
        self.fingers(True)
        self.env.settle(0.3)
        if not near or near[0][0] > self.arm["radius"]:
            self.fingers(False)
            return {"ok": False, "error": "the gripper closed on nothing"}
        self.hold(near[0][1])
        self.path([self.tool_pos() + self.retreat()])
        self.solidify()
        return {"ok": True, "holding": True}

    def hold(self, obj):
        m, d, g = self.m, self.d, self.grip_id
        b, e = m.body(obj).id, m.equality("hold_" + obj).id
        R = d.xmat[g].reshape(3, 3)
        rel, inv = np.zeros(4), np.zeros(4)
        mujoco.mju_negQuat(inv, d.xquat[g])
        mujoco.mju_mulQuat(rel, inv, d.xquat[b])
        # anchor, relative pose, torque scale, 'recompute relpose' marker
        m.eq_data[e] = np.r_[0, 0, 0, R.T @ (d.xpos[b] - d.xpos[g]), rel, 1, 0]
        self.bits(obj, 2)
        d.eq_active[e], self.held = 1, obj

    def solidify(self):
        for o in self.ghosts:
            if o != self.held:
                self.bits(o, 3)
        self.ghosts = []

    def bits(self, obj, v):
        for g in np.flatnonzero(self.m.geom_bodyid == self.m.body(obj).id):
            if self.m.geom_contype[g]:
                self.m.geom_contype[g] = self.m.geom_conaffinity[g] = v

    def release(self):
        if not self.held:
            return {"ok": False, "error": "not holding anything"}
        obj, self.held = self.held, None
        self.d.eq_active[self.m.equality("hold_" + obj).id] = 0
        self.fingers(False)
        self.env.settle(0.8)
        self.path([self.tool_pos() + self.retreat()])
        self.bits(obj, 3)
        return {"ok": True, "holding": False}

    def stow(self):
        self.path([self.tool_pos() + self.retreat()])
        self.solidify()
        self.path([self.to_world(self.arm["ready"])])
        return {"ok": True}

    def fingers(self, closed):
        for n, (o, c) in self.arm["fingers"].items():
            self.act(n, c if closed else o)


def m_adr(m, name):
    return m.jnt_qposadr[m.joint(P + name).id]


class G1(Robot):
    model_id, entry, label, root = "unitree_g1", "g1_with_hands", "Unitree G1 humanoid", "pelvis"
    height = 0.79
    cam_body, cam_pos = "torso_link", (0.09, 0, 0.44)
    speed, turn_speed = 0.7, 1.2
    _R = [f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                       "wrist_roll", "wrist_pitch", "wrist_yaw")]
    arm = dict(body="right_wrist_yaw_link", point=(0.13, 0.0, 0.0), joints=["waist_yaw_joint", *_R],
               acts=["waist_yaw_joint", *_R], seed=[0, -0.3, -0.2, 0, 0.3, 0, 0, 0], ready=(0.22, -0.33, 1.02),
               orient=np.eye(3), orient_weight=0.12, approach=(-0.05, 0, 0.13), radius=0.11,
               fingers={"right_hand_thumb_1_joint": (0, -0.5), "right_hand_thumb_2_joint": (0, -0.7),
                        "right_hand_index_0_joint": (0.1, 0.8), "right_hand_index_1_joint": (0.1, 0.9),
                        "right_hand_middle_0_joint": (0.1, 0.8), "right_hand_middle_1_joint": (0.1, 0.9)})

    def bind(self, env, start):
        super().bind(env, start)
        for n, v in (("left_shoulder_roll_joint", 0.2), ("left_shoulder_pitch_joint", 0.2), ("left_elbow_joint", 1.1)):
            self.d.qpos[self.q(n)] = v
            self.act(n, v)
        self.bind_arm()

    def legs(self):
        self.phase += 2 * np.pi * 1.3 * self.m.opt.timestep * (self.gait > 0)
        for side, off in (("left", 0), ("right", np.pi)):
            s, c = np.sin(self.phase + off), max(0.0, np.cos(self.phase + off))
            hip, knee = -0.35 * s * self.gait, 0.9 * c * self.gait
            self.act(f"{side}_hip_pitch_joint", hip - knee / 2)
            self.act(f"{side}_knee_joint", knee)
            self.act(f"{side}_ankle_pitch_joint", -hip - knee / 2)


class Go2(Robot):
    model_id, entry, label, root = "unitree_go2", "go2", "Unitree Go2 robot dog", "base"
    height = 0.29
    cam_body, cam_pos = "base", (0.33, 0, 0.06)
    cam_yaw, cam_pitch, cam_pitch0, fovy = (-60, 60), (-45, 45), 0.0, 75
    speed, turn_speed = 1.3, 1.8

    def edit(self, spec):
        super().edit(spec)
        for a in list(spec.actuators):
            if not a.name.startswith("base_"):
                spec.delete(a)
        for leg in ("FL", "FR", "RL", "RR"):
            for part in ("hip", "thigh", "calf"):
                position_actuator(spec, f"{leg}_{part}_joint", 80, 2, 45)

    def bind(self, env, start):
        super().bind(env, start)
        for leg in ("FL", "FR", "RL", "RR"):
            self.d.qpos[self.q(leg + "_thigh_joint")], self.d.qpos[self.q(leg + "_calf_joint")] = 0.86, -1.7
        self.legs()

    def legs(self):
        self.phase += 2 * np.pi * 2.4 * self.m.opt.timestep * (self.gait > 0)
        for leg, off in (("FL", 0), ("RR", 0), ("FR", np.pi), ("RL", np.pi)):
            s, c = np.sin(self.phase + off), max(0.0, np.cos(self.phase + off))
            self.act(leg + "_hip_joint_ctl", 0)
            self.act(leg + "_thigh_joint_ctl", 0.86 - 0.28 * s * self.gait + 0.2 * c * self.gait)
            self.act(leg + "_calf_joint_ctl", -1.7 - 0.5 * c * self.gait)


class Stretch(Robot):
    model_id, entry, label, root = "hello_robot_stretch_3", "stretch", "Hello Robot Stretch 3", "base_link"
    cam_body, cam_pos = "base_link", (0.01, 0.0, 1.47)
    cam_yaw, cam_pitch = (-175, 175), (-80, 30)
    speed, turn_speed, lateral = 0.5, 1.0, False
    # The arm telescopes out of the robot's right side (-y).
    arm = dict(body="link_grasp_center", point=(0, 0, 0),
               joints=["joint_lift", "joint_arm_l3", "joint_arm_l2", "joint_arm_l1", "joint_arm_l0", "joint_wrist_yaw"],
               acts=[], seed=[0.7, 0.02, 0.02, 0.02, 0.02, 0], ready=(-0.02, -0.46, 0.95), orient=None,
               orient_weight=0.0, approach=(0, 0.2, 0.03), radius=0.10, fingers={"gripper": (0.04, -0.005)})

    def bind(self, env, start):
        super().bind(env, start)
        self.arm = dict(self.arm, orient=np.eye(3))
        self.bind_arm()

    def couple(self, q):
        q[1:5] = q[1:5].mean()
        return q

    def arm_ctrl(self, q):
        self.act("lift", q[0])
        self.act("arm", q[1:5].sum())
        self.act("wrist_yaw", q[5])

    def legs(self):
        for w in ("left_wheel_vel", "right_wheel_vel"):
            self.act(w, 5.0 * self.gait)


class TidyBot(Robot):
    model_id, entry, label, root = "stanford_tidybot", "tidybot", "Stanford TidyBot++ (Kinova Gen3 on a holonomic base)", "base_link"
    base = ("joint_x", "joint_y", "joint_th")
    cam_body, cam_pos = "base_link", (-0.05, 0.22, 1.35)
    cam_yaw, cam_pitch, cam_pitch0 = (-120, 120), (-80, 20), -40.0
    speed, turn_speed = 0.7, 1.3
    arm = dict(body="base", point=(0, 0, 0.145), joints=[f"joint_{i}" for i in range(1, 8)],
               acts=[f"joint_{i}" for i in range(1, 8)], seed=[0, 0.262, 3.142, -2.269, 0, -0.6, 1.571],
               ready=(0.45, 0, 0.72), orient=[[1, 0, 0], [0, -1, 0], [0, 0, -1]], orient_weight=0.3,
               approach=(0, 0, 0.13), radius=0.10, fingers={"fingers_actuator": (0, 180)})

    def edit(self, spec):
        """Already planar in Menagerie."""

    def base_act(self, i):
        return self.base[i]

    def bind(self, env, start):
        super().bind(env, start)
        self.bind_arm()


class X2(Robot):
    model_id, entry, label, root = "skydio_x2", "x2", "Skydio X2 quadrotor", "x2"
    cam_body, cam_pos = "x2", (0.17, 0, 0.02)
    cam_yaw, cam_pitch, cam_pitch0, fovy = (0, 0), (-90, 45), 0.0, 60
    speed, turn_speed = 2.0, 1.2
    contact = (3, 0)
    takeoff = 1.5

    def edit(self, spec):
        """Flies on its own rotors; keep the free joint."""

    def start(self, x, y, yaw):
        m, i = self.m, self.root_id
        self.ref = np.array([x, y, self.takeoff, np.radians(yaw)])
        self.vref = np.zeros(3)
        a = m.jnt_qposadr[m.body_jntadr[i]]
        self.adr, self.vadr = a, m.jnt_dofadr[m.body_jntadr[i]]
        self.d.qpos[a : a + 3] = self.ref[:3]
        self.d.qpos[a + 3 : a + 7] = [np.cos(self.ref[3] / 2), 0, 0, np.sin(self.ref[3] / 2)]
        Ri = np.zeros(9)
        mujoco.mju_quat2Mat(Ri, m.body_iquat[i])
        Ri = Ri.reshape(3, 3)
        self.mass, self.com = m.body_mass[i], m.body_ipos[i].copy()
        self.inertia = Ri @ np.diag(m.body_inertia[i]) @ Ri.T
        self.rotors = [m.actuator(P + f"thrust{k}").id for k in range(1, 5)]
        r = np.array([m.site_pos[m.site(P + f"thrust{k}").id] - self.com for k in range(1, 5)])
        mix = np.array([np.ones(4), r[:, 1], -r[:, 0], [m.actuator_gear[a][5] for a in self.rotors]])
        self.unmix = np.linalg.inv(mix)

    def pose(self):
        R = self.d.xmat[self.root_id].reshape(3, 3)
        x, y, _ = self.d.xpos[self.root_id]
        return np.array([x, y, np.arctan2(R[1, 0], R[0, 0])])

    def tick(self):
        d = self.d
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, d.qpos[self.adr + 3 : self.adr + 7])
        R = R.reshape(3, 3)
        pos, vel, w = d.qpos[self.adr : self.adr + 3], d.qvel[self.vadr : self.vadr + 3], d.qvel[self.vadr + 3 : self.vadr + 6]
        acc = np.clip(5.0 * (self.ref[:3] - pos) + 3.6 * (self.vref - vel), -5, 5) + [0, 0, 9.81]
        z = acc / np.linalg.norm(acc)
        y = np.cross(z, [np.cos(self.ref[3]), np.sin(self.ref[3]), 0])
        y /= np.linalg.norm(y)
        Rd = np.column_stack([np.cross(y, z), y, z])
        E = Rd.T @ R - R.T @ Rd
        eR = 0.5 * np.array([E[2, 1], E[0, 2], E[1, 0]])
        torque = self.inertia @ (-120 * eR - 20 * w) + np.cross(w, self.inertia @ w)
        d.ctrl[self.rotors] = np.clip(self.unmix @ np.r_[self.mass * acc @ R[:, 2], torque], 0, 13)

    def fly(self, forward, left, up, turn_deg):
        begin, z0, dt = self.pose(), self.d.xpos[self.root_id][2], self.m.opt.timestep
        yaw0, turn = self.ref[3], np.radians(turn_deg)
        n = int(abs(turn) / self.turn_speed / dt)
        for k in range(n):
            self.ref[3] = yaw0 + turn * (k + 1) / n
            self.env.step()
        self.ref[3] = yaw0 + turn
        delta = Rz(self.ref[3]) @ np.array([forward, left, up], float)
        dist, origin, crashed = np.linalg.norm(delta), self.ref[:3].copy(), False
        hits = self.env.contacts
        s = v = 0.0
        while s < dist and not self.env.over:
            v = min(v + 2.0 * dt, self.speed, np.sqrt(2 * 1.5 * max(dist - s, 1e-4)) + 0.02)
            s = min(dist, s + v * dt)
            self.ref[:3], self.vref = origin + delta * (s / dist), delta / dist * v
            self.env.step()
            if self.env.contacts > hits:  # bumped something: hover where we are
                self.ref[:3], crashed = self.d.xpos[self.root_id].copy() - 0.4 * delta / dist, True
                break
        self.vref = np.zeros(3)
        self.env.settle(1.5)
        moved = Rz(-begin[2]) @ (self.d.xpos[self.root_id] - [begin[0], begin[1], z0])
        return {"moved_forward_m": round(moved[0], 2), "moved_left_m": round(moved[1], 2), "moved_up_m": round(moved[2], 2),
                "turned_deg": round(float(np.degrees(wrap(self.pose()[2] - begin[2]))), 1), "hit_something": crashed}
