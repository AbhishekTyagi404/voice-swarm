"""Self-contained checks for perception/slam: no dataset or simulator needed.

A textured wall is rendered with a pinhole camera on a known path; the VO must
follow it to within a few centimetres.
"""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from perception.slam import Intrinsics, RgbdVO, ate  # noqa: E402
from perception.slam.metrics import umeyama  # noqa: E402

K = Intrinsics(500.0, 500.0, 320.0, 240.0)
WALL_Z, WALL_SIZE, TEX = 3.0, 6.0, 1024


def _texture(seed=0):
    rng = np.random.default_rng(seed)
    tex = np.full((TEX, TEX, 3), 128, np.uint8)
    for _ in range(600):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        p = tuple(int(v) for v in rng.integers(0, TEX, 2))
        if rng.random() < 0.5:
            cv2.circle(tex, p, int(rng.integers(4, 25)), c, -1)
        else:
            s = int(rng.integers(6, 40))
            cv2.rectangle(tex, p, (p[0] + s, p[1] + s), c, -1)
    return tex


def _render(tex, T_wc):
    """Image and depth of the wall z = WALL_Z seen from camera-to-world pose T_wc."""
    T_cw = np.linalg.inv(T_wc)
    s = WALL_SIZE / TEX
    S = np.array([[s, 0, -WALL_SIZE / 2], [0, s, -WALL_SIZE / 2], [0, 0, 1]])  # tex px -> wall (x, y)
    R, t = T_cw[:3, :3], T_cw[:3, 3]
    H = K.K @ np.column_stack([R[:, 0], R[:, 1], WALL_Z * R[:, 2] + t]) @ S
    img = cv2.warpPerspective(tex, H, (640, 480))
    u, v = np.meshgrid(np.arange(640), np.arange(480))
    rays = np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones_like(u, float)], -1)
    d_w = rays @ T_wc[:3, :3].T
    lam = (WALL_Z - T_wc[2, 3]) / d_w[..., 2]       # depth along camera z (ray z = 1)
    return img, lam.astype(np.float32)


def _pose(k):
    a = k / 60 * 2 * np.pi
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.array([0.05 * np.sin(a), 0.08 * np.sin(a), 0.03 * np.cos(a)]))[0]
    T[:3, 3] = [0.4 * np.sin(a), 0.2 * np.sin(2 * a), 0.3 * (1 - np.cos(a))]
    return T


def test_umeyama_recovers_rigid_transform():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(50, 3))
    R = cv2.Rodrigues(np.array([0.3, -0.2, 0.5]))[0]
    t = np.array([1.0, -2.0, 0.5])
    R_est, t_est = umeyama(src, src @ R.T + t)
    assert np.allclose(R_est, R, atol=1e-9) and np.allclose(t_est, t, atol=1e-9)


def test_vo_tracks_textured_wall():
    tex = _texture()
    vo = RgbdVO(K)
    ts, est, gt = [], [], []
    for k in range(60):
        T = _pose(k)
        img, depth = _render(tex, T)
        r = vo.track(img, depth)
        ts.append(k / 30)
        est.append(r.T_wc)
        gt.append(T)
    ts = np.array(ts)
    res = ate(ts, np.array(gt), ts, np.array(est))
    assert res["ate_rmse"] < 0.03, res["ate_rmse"]
    assert len(vo.keyframes) < 30          # not every frame is a keyframe
