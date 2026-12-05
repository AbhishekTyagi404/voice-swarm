"""Feed the VO from the PyBullet drone camera (sims/pybullet_backend.py::camera_rgbd).

UNTESTED on this branch: PyBullet was not installable where it was written.
Try it on the Windows setup first.

Frames: PyBullet's camera looks along the drone's body x axis with body z up.
OpenCV's optical frame is x right, y down, z forward, so

    camera z = body x,  camera x = -body y,  camera y = -body z.

The VO is started at the drone's ground-truth pose at takeoff (on a real drone a
marker such as an ArUco tag could play this role); after that it only uses images.
"""
from __future__ import annotations

import numpy as np

from .rgbd_io import intrinsics_from_vfov
from .vo import RgbdVO, VOConfig

R_BODY_CAM = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)   # columns: cam axes in body
T_BODY_CAM = np.eye(4)
T_BODY_CAM[:3, :3] = R_BODY_CAM
T_BODY_CAM[:3, 3] = [0.03, 0, 0]                                    # 3 cm forward, as in camera_rgbd


class PyBulletVO:
    """Wraps RgbdVO so it returns the drone's world position, like get_positions()."""

    def __init__(self, backend, drone: int = 0, w: int = 640, h: int = 480, vfov: float = 69.0,
                 cfg: VOConfig | None = None):
        import pybullet as p
        self.backend, self.drone, self.w, self.h, self.vfov = backend, drone, w, h, vfov
        pos = backend.positions3d()[drone]
        R = np.array(p.getMatrixFromQuaternion(backend.obs[drone, 3:7])).reshape(3, 3)
        T_w_body = np.eye(4)
        T_w_body[:3, :3], T_w_body[:3, 3] = R, pos
        self.vo = RgbdVO(intrinsics_from_vfov(w, h, vfov), cfg, T_init=T_w_body @ T_BODY_CAM)
        self.T_cam_body = np.linalg.inv(T_BODY_CAM)

    def step(self):
        """Grab one frame, track it, return (xyz_world, TrackResult)."""
        rgb, depth = self.backend.camera_rgbd(self.drone, self.w, self.h, self.vfov)
        rgb = rgb[:, :, ::-1].copy()            # PyBullet gives RGB, OpenCV expects BGR
        r = self.vo.track(rgb, depth)
        T_w_body = r.T_wc @ self.T_cam_body
        return T_w_body[:3, 3], r
