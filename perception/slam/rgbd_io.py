"""Camera input: TUM-style RGB-D sequences and pinhole intrinsics.

Anything that yields (timestamp, rgb, depth_in_metres) can feed RgbdVO.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 640
    height: int = 480

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], float)


# Published TUM RGB-D Freiburg 1 calibration (also used by the synthetic test data)
TUM_FR1 = Intrinsics(517.306408, 516.469215, 318.643040, 255.313989)


def intrinsics_from_vfov(width: int, height: int, vfov_deg: float) -> Intrinsics:
    """PyBullet's computeProjectionMatrixFOV takes the *vertical* field of view."""
    f = (height / 2) / np.tan(np.radians(vfov_deg) / 2)
    return Intrinsics(f, f, width / 2, height / 2, width, height)


class TumSequence:
    """Iterate (t, rgb, depth_m) over a TUM RGB-D folder with associations.txt."""

    def __init__(self, folder: str, assoc: str | None = None, depth_factor: float = 5000.0):
        self.folder = folder
        self.depth_factor = depth_factor
        assoc = assoc or os.path.join(folder, "associations.txt")
        self.rows = []
        with open(assoc) as f:
            for line in f:
                if line.strip() and not line.startswith("#"):
                    t_rgb, rgb, _t_d, dep = line.split()[:4]
                    self.rows.append((float(t_rgb), rgb, dep))

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        for t, rgb, dep in self.rows:
            img = cv2.imread(os.path.join(self.folder, rgb), cv2.IMREAD_COLOR)
            d = cv2.imread(os.path.join(self.folder, dep), cv2.IMREAD_UNCHANGED)
            yield t, img, d.astype(np.float32) / self.depth_factor


def read_tum(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Return timestamps (N,) and 4x4 camera-to-world poses (N,4,4)."""
    ts, Ts = [], []
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            v = [float(x) for x in line.split()]
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat(v[4:8]).as_matrix()
            T[:3, 3] = v[1:4]
            ts.append(v[0])
            Ts.append(T)
    return np.array(ts), np.array(Ts)


def write_tum(path: str, ts, Ts) -> None:
    with open(path, "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for t, T in zip(ts, Ts):
            q = Rotation.from_matrix(T[:3, :3]).as_quat()
            p = T[:3, 3]
            f.write(f"{t:.6f} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")
