"""Scene construction on top of mujoco.MjSpec.

Contact bits (contype, conaffinity):
  floor        (2, 2)   carries objects; ground robots are held by planar joints
  furniture    (3, 3)   collides with everything
  loose object (3, 3)   becomes (2, 2) while held, so it cannot fight the gripper
  ground robot (1, 0)   hits furniture and objects, never itself or the floor
  drone        (3, 0)   as above, plus the floor
"""

from __future__ import annotations

import mujoco
import numpy as np

from . import textures

G = mujoco.mjtGeom
VISUAL, COLLISION = 2, 3
# name -> (roughness, metallic, metres covered by one texture tile)
SURFACES = {
    "oak_floor": (0.45, 0, 1.2), "walnut": (0.4, 0, 0.9), "pine": (0.6, 0, 0.9),
    "brick": (0.9, 0, 1.0), "sandstone": (0.9, 0, 1.8), "tile": (0.25, 0, 0.8),
    "paving": (0.85, 0, 1.6), "asphalt": (0.95, 0, 2.5), "concrete": (0.9, 0, 2.5),
    "plaster": (0.95, 0, 2.5), "grass": (1.0, 0, 2.0), "gravel": (1.0, 0, 1.5),
    "fabric": (1.0, 0, 0.6), "rug": (1.0, 0, 0.8), "marble": (0.2, 0, 1.2),
}


def yaw_quat(deg: float) -> list[float]:
    a = np.radians(deg) / 2
    return [np.cos(a), 0, 0, np.sin(a)]


class World:
    def __init__(self, floor: str, floor_size=(12, 12), outdoor=False):
        self.spec = s = mujoco.MjSpec()
        s.assets = {}
        s.option.timestep = 0.002
        s.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET  # Env raises instead
        s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        s.option.impratio = 10
        s.visual.map.znear = 0.01
        s.visual.map.zfar = 80
        s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 960
        s.stat.extent, s.stat.center = 3.0, [0, 0, 1]
        s.visual.headlight.ambient[:] = 0.35
        s.visual.headlight.diffuse[:] = 0.2
        sky = ((86, 138, 205), (206, 220, 232)) if outdoor else ((205, 210, 214), (225, 226, 224))
        s.assets["sky.png"] = textures.gradient_sky(*sky)
        flat = textures.gradient_sky(sky[0], sky[0])
        ground = textures.gradient_sky(sky[1], sky[1])
        s.assets["sky_up.png"], s.assets["sky_dn.png"] = flat, ground
        t = s.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX)
        t.cubefiles = ["sky.png", "sky.png", "sky_up.png", "sky_dn.png", "sky.png", "sky.png"]
        self.root = s.worldbody
        # Photometric lighting for Filament; the classic renderer ignores `intensity`.
        self.root.add_light(name="ambient", type=mujoco.mjtLightType.mjLIGHT_IMAGE, texture="sky",
                            intensity=17000 if outdoor else 9000, diffuse=[0, 0, 0], specular=[0, 0, 0])
        self.objects: list[str] = []  # graspable free bodies
        self.hazards: set[str] = set()  # bodies whose contact is a critical failure
        self._n = 0
        self._mats: dict = {}
        fx, fy = floor_size
        self.box((0, 0, -0.05), (2 * fx, 2 * fy, 0.1), floor, collide=False)
        self.root.add_geom(name="floor", type=G.mjGEOM_PLANE, size=[fx, fy, 0.1], group=COLLISION,
                           contype=2, conaffinity=2, friction=[1, 0.02, 0.01], condim=6)

    def _id(self, kind: str) -> str:
        self._n += 1
        return f"{kind}{self._n}"

    # -- materials ---------------------------------------------------------
    def image_material(self, data: bytes, rough=0.6, emission=0.0) -> str:
        n = self._id("img")
        self.spec.assets[n + ".png"] = data
        self.spec.add_texture(name=n, type=mujoco.mjtTexture.mjTEXTURE_2D, file=n + ".png")
        m = self.spec.add_material(name=n, roughness=rough, metallic=0, emission=emission)
        m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = n
        return n

    def material(self, mat, rough=0.6, metal=0.0, emission=0.0) -> str:
        """`mat` is a SURFACES name, an existing material name, or an rgb(a) tuple."""
        if isinstance(mat, str):
            if mat not in SURFACES:
                return mat
            if mat not in self._mats:
                r, _, _ = SURFACES[mat]
                self._mats[mat] = self.image_material(textures.surface(mat), r)
            return self._mats[mat]
        rgba = tuple(mat) + (1.0,) * (4 - len(mat))
        key = (rgba, rough, metal, emission)
        if key not in self._mats:
            n = self._mats[key] = self._id("mat")
            self.spec.add_material(name=n, rgba=rgba, roughness=rough, metallic=metal, emission=emission)
        return self._mats[key]

    # -- shapes ------------------------------------------------------------
    def body(self, name: str, pos, yaw=0.0, free=False, mocap=False, hazard=False):
        b = self.root.add_body(name=name, pos=list(pos), quat=yaw_quat(yaw), mocap=mocap)
        if free:
            b.add_freejoint()
            self.objects.append(name)
        if hazard:
            self.hazards.add(name)
        return b

    def _geom(self, parent, kind, pos, size, mat, collide, mass, quat=None, **mk):
        contact = dict(contype=3, conaffinity=3) if collide else dict(contype=0, conaffinity=0)
        kw = dict(type=kind, pos=list(pos), size=list(size) + [0] * (3 - len(size)),
                  material=self.material(mat, **mk), group=VISUAL, **contact)
        if quat is not None:
            kw["quat"] = list(quat)
        if mass is not None:
            kw["mass"] = mass
            kw.update(condim=6, friction=[1.0, 0.02, 0.01])
        return (parent or self.root).add_geom(**kw)

    def box(self, pos, size, mat, yaw=0.0, parent=None, collide=True, mass=None, **mk):
        """Axis-aligned box from full extents. Textured boxes get metric UVs."""
        half = [x / 2 for x in size]
        if not (isinstance(mat, str) and mat in SURFACES):
            return self._geom(parent, G.mjGEOM_BOX, pos, half, mat, collide, mass, yaw_quat(yaw), **mk)
        tile, n = SURFACES[mat][2], self._id("box")
        me = self.spec.add_mesh(name=n)
        V, F, T, k = [], [], [], 0
        for ax in range(3):
            u, v = [(1, 2), (0, 2), (0, 1)][ax]
            for sgn in (-1, 1):
                for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    p = [0.0] * 3
                    p[ax], p[u], p[v] = sgn * half[ax], su * half[u], sv * half[v]
                    V += p
                    T += [(su + 1) * half[u] / tile, 1 - (sv + 1) * half[v] / tile]
                order = [0, 1, 2, 0, 2, 3] if (sgn > 0) != (ax == 1) else [0, 2, 1, 0, 3, 2]
                F += [k + o for o in order]
                k += 4
        me.uservert, me.userface, me.usertexcoord = V, F, T
        g = (parent or self.root).add_geom(
            type=G.mjGEOM_MESH, meshname=n, pos=list(pos), quat=yaw_quat(yaw), group=VISUAL,
            contype=0, conaffinity=0, material=self.material(mat), mass=0)
        if collide:
            (parent or self.root).add_geom(
                type=G.mjGEOM_BOX, pos=list(pos), quat=yaw_quat(yaw), size=half, group=COLLISION,
                contype=3, conaffinity=3, mass=mass or 0)
        return g

    def cyl(self, pos, r, h, mat, parent=None, collide=True, mass=None, quat=None, **mk):
        return self._geom(parent, G.mjGEOM_CYLINDER, pos, [r, h / 2], mat, collide, mass, quat, **mk)

    def ball(self, pos, r, mat, parent=None, collide=True, mass=None, **mk):
        size = [r, 0, 0] if np.isscalar(r) else list(r)
        kind = G.mjGEOM_SPHERE if np.isscalar(r) else G.mjGEOM_ELLIPSOID
        return self._geom(parent, kind, pos, size, mat, collide, mass, **mk)

    def rod(self, a, b, r, mat, parent=None, collide=True, **mk):
        kw = dict(contype=3, conaffinity=3) if collide else dict(contype=0, conaffinity=0)
        return (parent or self.root).add_geom(
            type=G.mjGEOM_CAPSULE, fromto=[*a, *b], size=[r, 0, 0], group=VISUAL,
            material=self.material(mat, **mk), **kw)

    def panel(self, pos, w, h, image: bytes, normal_yaw=0.0, tilt=0.0, parent=None, emission=0.0):
        """Flat image. The face points along normal_yaw, tilted up by `tilt` degrees."""
        n = self._id("quad")
        me = self.spec.add_mesh(name=n, inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        a, b = w / 2, h / 2
        me.uservert = [0, -a, -b, 0, a, -b, 0, a, b, 0, -a, b]
        me.userface, me.usertexcoord = [0, 1, 2, 0, 2, 3], [0, 1, 1, 1, 1, 0, 0, 0]
        q, t = np.zeros(4), -np.radians(tilt) / 2
        mujoco.mju_mulQuat(q, np.array(yaw_quat(normal_yaw)), np.array([np.cos(t), 0, np.sin(t), 0]))
        return (parent or self.root).add_geom(
            type=G.mjGEOM_MESH, meshname=n, pos=list(pos), quat=q, group=VISUAL, mass=0,
            contype=0, conaffinity=0, material=self.image_material(image, emission=emission))

    def sign(self, pos, w, h, text, normal_yaw=0.0, parent=None, px=512, **kw):
        img = textures.text_sign(text, (px, max(32, int(px * h / w))), **kw)
        return self.panel(pos, w, h, img, normal_yaw, parent=parent)

    def sun(self, direction=(-0.4, 0.55, -1.0)):
        self.root.add_light(name="sun", pos=[0, 0, 30], dir=list(direction), diffuse=[0.9, 0.87, 0.8],
                            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True, intensity=100000)

    def lamp(self, pos, power=0.5):
        self.root.add_light(pos=list(pos), dir=[0, 0, -1], diffuse=[power, power * 0.94, power * 0.85],
                            type=mujoco.mjtLightType.mjLIGHT_POINT, castshadow=False, intensity=600000 * power, range=12)
