"""Trajectory error: ATE after a rigid (Umeyama, no scale) alignment, and RPE.

Same numbers `evo_ape tum gt est -a` reports.
"""
from __future__ import annotations

import numpy as np


def associate(t_gt, t_est, max_dt=0.02):
    """Index pairs (i_gt, i_est) whose timestamps are within max_dt."""
    pairs = []
    for j, t in enumerate(t_est):
        i = int(np.argmin(np.abs(t_gt - t)))
        if abs(t_gt[i] - t) <= max_dt:
            pairs.append((i, j))
    return np.array(pairs, int)


def umeyama(src, dst):
    """R, t minimising ||dst - (R src + t)|| (no scale: RGB-D is metric)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    C = (dst - mu_d).T @ (src - mu_s) / len(src)
    U, _, Vt = np.linalg.svd(C)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    return R, mu_d - R @ mu_s


def _rot_angle_deg(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def ate(t_gt, T_gt, t_est, T_est):
    """Return dict with ATE RMSE (m), rotation RMSE (deg) and per-frame errors."""
    pr = associate(t_gt, t_est)
    G, E = T_gt[pr[:, 0]], T_est[pr[:, 1]]
    R, t = umeyama(E[:, :3, 3], G[:, :3, 3])
    A = np.eye(4)
    A[:3, :3], A[:3, 3] = R, t
    E_al = A @ E
    err = np.linalg.norm(E_al[:, :3, 3] - G[:, :3, 3], axis=1)
    rot = np.array([_rot_angle_deg(g[:3, :3].T @ e[:3, :3]) for g, e in zip(G, E_al)])
    return {"ate_rmse": float(np.sqrt((err ** 2).mean())), "ate_max": float(err.max()),
            "rot_rmse_deg": float(np.sqrt((rot ** 2).mean())), "n": len(pr),
            "err": err, "gt_xyz": G[:, :3, 3], "est_xyz": E_al[:, :3, 3], "t": t_est[pr[:, 1]]}


def rpe(t_gt, T_gt, t_est, T_est, delta=1):
    """Relative pose error per `delta` frames: translation RMSE (m)."""
    pr = associate(t_gt, t_est)
    G, E = T_gt[pr[:, 0]], T_est[pr[:, 1]]
    errs = []
    for k in range(len(G) - delta):
        dg = np.linalg.inv(G[k]) @ G[k + delta]
        de = np.linalg.inv(E[k]) @ E[k + delta]
        errs.append(np.linalg.norm((np.linalg.inv(dg) @ de)[:3, 3]))
    errs = np.array(errs)
    return float(np.sqrt((errs ** 2).mean()))
