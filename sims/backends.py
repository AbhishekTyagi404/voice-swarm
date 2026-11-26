"""Swarm backends behind one interface, so the same planner drives a simulator or the real lab.

Design borrowed from the InputDeviceInterface / InputDeviceContext split in the SLAM codebase:
an abstract interface, concrete implementations, and a context that picks one at setup time.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class SwarmBackend(ABC):
    @abstractmethod
    def setup(self, n: int) -> np.ndarray:
        """Connect / spawn and return initial (n,2) positions."""

    @abstractmethod
    def get_positions(self) -> np.ndarray:
        """Latest (n,2) positions (mocap in the lab)."""

    @abstractmethod
    def send_velocities(self, v: np.ndarray, dt: float) -> None:
        """Apply (n,2) velocity commands for one tick."""

    def shutdown(self) -> None:
        pass


class SimBackend(SwarmBackend):
    """First-order kinematic sim with optional mocap-like noise and per-drone dropout."""

    def __init__(self, noise_std=0.0, seed=0, start="random", arena=None):
        self.rng = np.random.default_rng(seed)
        self.noise_std = noise_std
        self.start = start
        self.arena = arena

    def setup(self, n):
        a = self.arena
        if self.start == "row":
            self.p = np.c_[np.linspace(-2, 2, n), np.full(n, -2.2)]
        else:
            lo = np.array([a.xmin + 0.6, a.ymin + 0.6])
            hi = np.array([a.xmax - 0.6, a.ymax - 0.6])
            pts = []
            while len(pts) < n:  # rejection-sample a collision-free start
                c = self.rng.uniform(lo, hi)
                if all(np.linalg.norm(c - q) > 0.5 for q in pts):
                    pts.append(c)
            self.p = np.array(pts)
        return self.get_positions()

    def get_positions(self):
        return self.p + self.rng.normal(0, self.noise_std, self.p.shape) if self.noise_std else self.p.copy()

    def send_velocities(self, v, dt):
        self.p = self.p + v * dt


class CrazyswarmBackend(SwarmBackend):
    """Sketch for the lab: Crazyswarm2 (ROS 2) + mocap. NOT tested on hardware.

    Uses crazyflie_py's high-level API. Velocity commands are integrated into position
    setpoints and streamed with cmdPosition at the control rate; altitude is held constant
    because the planner works in the plane.
    """

    def __init__(self, height=1.0):
        self.height = height

    def setup(self, n):
        from crazyflie_py import Crazyswarm  # available inside a sourced Crazyswarm2 workspace
        self.swarm = Crazyswarm()
        self.th = self.swarm.timeHelper
        self.cfs = self.swarm.allcfs.crazyflies[:n]
        self.swarm.allcfs.takeoff(targetHeight=self.height, duration=2.5)
        self.th.sleep(3.0)
        self.sp = self.get_positions()
        return self.sp.copy()

    def get_positions(self):
        return np.array([cf.get_position()[:2] for cf in self.cfs])

    def send_velocities(self, v, dt):
        self.sp = self.get_positions() + v * dt
        for cf, (x, y) in zip(self.cfs, self.sp):
            cf.cmdPosition([float(x), float(y), self.height], yaw=0.0)

    def shutdown(self):
        for cf in self.cfs:
            cf.notifySetpointsStop()
        self.swarm.allcfs.land(targetHeight=0.04, duration=2.5)
        self.th.sleep(3.0)


def make_backend(kind, arena, **kw):
    if kind == "sim":
        return SimBackend(arena=arena, **kw)
    if kind == "crazyswarm":
        return CrazyswarmBackend(**kw)
    raise ValueError(kind)
