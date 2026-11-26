"""PyBullet physics backend using gym-pybullet-drones (Crazyflie CF2X + DSL PID controller).

The 2D planner outputs planar velocities. Here each drone's DSLPIDControl tracks a short-horizon
position target (current xy + v * dt, i.e. ~no position error) at a fixed altitude, with v as the velocity
feed-forward. That is close to how cmdPosition streaming will work on the real Crazyflies.

Install (on your PC): see README "Setup". Written against gym-pybullet-drones 2.2.0 API:
CtrlAviary(drone_model, num_drones, initial_xyzs, pyb_freq, ctrl_freq, gui, ...),
env.step(action) -> obs (N,20) with xyz in obs[:, 0:3],
DSLPIDControl.computeControlFromState(control_timestep, state, target_pos, target_rpy, target_vel).
"""
from __future__ import annotations

import time

import numpy as np

from sims.backends import SwarmBackend


class PyBulletBackend(SwarmBackend):
    def __init__(self, arena, height=1.0, gui=True, ctrl_freq=48, pyb_freq=240,
                 lookahead=None, seed=0, realtime=True):
        self.arena = arena
        self.height = height
        self.gui = gui
        self.ctrl_freq = ctrl_freq
        self.pyb_freq = pyb_freq
        # A target far ahead of the drone leaves a constant position error while moving; DSL PID's
        # position integral (clip +-2 m*s, I=0.05 N/(m*s)) then winds up to ~0.1 N (~21 deg tilt) and
        # flings the drone when a new command reverses direction (seed 4: 61 deg, 2.38 m/s, 0.123 m).
        # Lookahead of one control step means the PID tracks velocity, the planner owns position.
        self.lookahead = lookahead if lookahead is not None else 1.0 / ctrl_freq
        self.rng = np.random.default_rng(seed)
        self.realtime = realtime
        self.dt = 1.0 / ctrl_freq

    # --- setup ---------------------------------------------------------
    def _random_start(self, n):
        a = self.arena
        lo = np.array([a.xmin + 0.6, a.ymin + 0.6])
        hi = np.array([a.xmax - 0.6, a.ymax - 0.6])
        pts = []
        while len(pts) < n:
            c = self.rng.uniform(lo, hi)
            if all(np.linalg.norm(c - q) > 0.5 for q in pts):
                pts.append(c)
        return np.array(pts)

    def setup(self, n):
        from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
        from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
        from gym_pybullet_drones.utils.enums import DroneModel, Physics

        self.n = n
        xy = self._random_start(n)
        init = np.c_[xy, np.full(n, 0.05)]
        self.env = CtrlAviary(drone_model=DroneModel.CF2X, num_drones=n, initial_xyzs=init,
                              initial_rpys=np.zeros((n, 3)), physics=Physics.PYB,
                              pyb_freq=self.pyb_freq, ctrl_freq=self.ctrl_freq,
                              gui=self.gui, user_debug_gui=False)
        self.ctrl = [DSLPIDControl(drone_model=DroneModel.CF2X) for _ in range(n)]
        self.action = np.zeros((n, 4))
        self.obs, *_ = self.env.step(self.action)
        self.z_target = np.full(n, 0.05)
        self._setup_view()
        self.takeoff(duration=2.5)
        return self.get_positions()

    # --- visualisation (GUI only) ----------------------------------------
    COLORS = [[0.12, 0.47, 0.71], [1.0, 0.5, 0.05], [0.17, 0.63, 0.17], [0.84, 0.15, 0.16],
              [0.58, 0.4, 0.74], [0.55, 0.34, 0.29], [0.89, 0.47, 0.76], [0.5, 0.5, 0.5],
              [0.74, 0.74, 0.13], [0.09, 0.75, 0.81]]

    def _setup_view(self):
        if not self.gui:
            return
        import pybullet as p
        cid = self.env.getPyBulletClient()
        try:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=cid)  # hide side panels
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0, physicsClientId=cid)  # shadows look like ghost drones
            p.resetDebugVisualizerCamera(cameraDistance=6.5, cameraYaw=0, cameraPitch=-65,
                                         cameraTargetPosition=[0, 0, 0], physicsClientId=cid)
            a = self.arena  # room outline on the floor
            corners = [(a.xmin, a.ymin), (a.xmax, a.ymin), (a.xmax, a.ymax), (a.xmin, a.ymax)]
            for (x0, y0), (x1, y1) in zip(corners, corners[1:] + corners[:1]):
                p.addUserDebugLine([x0, y0, 0.01], [x1, y1, 0.01], [0.2, 0.2, 0.2], 2, physicsClientId=cid)
        except Exception as e:
            print("[view] camera setup skipped:", e)
        self._prev = None
        self._text_id = -1
        self._slot_ids = []
        self._last_slots = None
        self._vis_k = 0

    def visualize(self, label, slots):
        """Trails behind each drone, an X at each target slot, and the current behavior as text."""
        if not self.gui:
            return
        import pybullet as p
        cid = self.env.getPyBulletClient()
        self._vis_k += 1
        if self._vis_k % 6:  # fewer debug items (PyBullet warns "User debug draw failed" when flooded)
            return
        try:
            P = self.positions3d()
            if self._prev is not None:
                for j in range(self.n):
                    p.addUserDebugLine(self._prev[j], P[j], self.COLORS[j % 10], 3, lifeTime=3.0,
                                       physicsClientId=cid)
            self._prev = P.copy()
            kw = {"replaceItemUniqueId": self._text_id} if self._text_id >= 0 else {}
            self._text_id = p.addUserDebugText(label, [self.arena.xmin + 0.2, self.arena.ymax + 0.3, 1.8],
                                               [0, 0, 0], textSize=1.6, physicsClientId=cid, **kw)
            if slots is None and self._slot_ids:  # orbiting: targets move, so hide stale X markers
                for i in self._slot_ids:
                    p.removeUserDebugItem(i, physicsClientId=cid)
                self._slot_ids, self._last_slots = [], None
            if slots is not None and (self._last_slots is None or np.abs(slots - self._last_slots).max() > 0.05):
                for i in self._slot_ids:
                    p.removeUserDebugItem(i, physicsClientId=cid)
                self._slot_ids = []
                for j, (x, y) in enumerate(slots):
                    c, z, d = self.COLORS[j % 10], self.z_target[j], 0.08
                    self._slot_ids.append(p.addUserDebugLine([x - d, y - d, z], [x + d, y + d, z], c, 2, physicsClientId=cid))
                    self._slot_ids.append(p.addUserDebugLine([x - d, y + d, z], [x + d, y - d, z], c, 2, physicsClientId=cid))
                self._last_slots = np.array(slots, copy=True)
        except Exception as e:
            print("[view] visualize disabled:", e)
            self.gui = False

    # --- helpers --------------------------------------------------------
    def _tick(self, target_xyz, target_vel_xyz):
        t0 = time.time()
        for j in range(self.n):
            self.action[j], _, _ = self.ctrl[j].computeControlFromState(
                control_timestep=self.env.CTRL_TIMESTEP, state=self.obs[j],
                target_pos=target_xyz[j], target_rpy=np.zeros(3), target_vel=target_vel_xyz[j])
        self.obs, *_ = self.env.step(self.action)
        if self.gui and self.realtime:
            time.sleep(max(0.0, self.dt - (time.time() - t0)))

    def positions3d(self):
        return np.array(self.obs[:, 0:3])

    def takeoff(self, duration=2.5, ids=None):
        ids = range(self.n) if ids is None else ids
        start = self.positions3d()
        steps = int(duration * self.ctrl_freq)
        for k in range(steps):
            frac = (k + 1) / steps
            for j in ids:
                self.z_target[j] = 0.05 + frac * (self.height - 0.05)
            tgt = np.c_[start[:, :2], self.z_target]
            self._tick(tgt, np.zeros((self.n, 3)))

    def land(self, ids):
        for j in ids:
            self.z_target[j] = 0.03

    # --- SwarmBackend API ----------------------------------------------
    def get_positions(self):
        return self.positions3d()[:, :2].copy()

    def reset_integrators(self):
        """Called on every new command so no stored integral carries into the next manoeuvre."""
        for c in self.ctrl:
            c.integral_pos_e = np.zeros(3)
            c.integral_rpy_e = np.zeros(3)

    def send_velocities(self, v, dt):
        p = self.positions3d()
        tgt = np.c_[p[:, :2] + v * self.lookahead, self.z_target]
        vel = np.c_[v, np.zeros(self.n)]
        self._tick(tgt, vel)

    def camera_rgbd(self, drone=0, w=640, h=480, fov=69.0):
        """Forward-looking RGB-D from one drone (RealSense-like FOV). Input for the SLAM stretch goal."""
        import pybullet as p
        cid = self.env.getPyBulletClient()
        pos = self.positions3d()[drone]
        quat = self.obs[drone, 3:7]
        R = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        fwd, up = R @ np.array([1, 0, 0]), R @ np.array([0, 0, 1])
        view = p.computeViewMatrix(pos + 0.03 * fwd, pos + fwd, up)
        near, far = 0.05, 20.0
        proj = p.computeProjectionMatrixFOV(fov, w / h, near, far)
        _, _, rgb, depth_buf, _ = p.getCameraImage(w, h, view, proj, physicsClientId=cid)
        rgb = np.reshape(rgb, (h, w, 4))[:, :, :3].astype(np.uint8)
        depth_buf = np.reshape(depth_buf, (h, w))
        depth_m = far * near / (far - (far - near) * depth_buf)  # OpenGL buffer -> metres
        return rgb, depth_m.astype(np.float32)

    def shutdown(self):
        try:
            self.env.close()
        except Exception:
            pass
