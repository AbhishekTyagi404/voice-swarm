"""Keyframe-based RGB-D visual odometry.

Pipeline per frame (the standard feature-based RGB-D front end):
  1. ORB features (1000 features, scale 1.2, 8 levels, FAST 20)
  2. match to the reference keyframe (Hamming + ratio test, not float FLANN)
  3. back-project the keyframe's matched keypoints with its depth -> 3D points
  4. solvePnPRansac(3D in keyframe, 2D in current) -> T_cur<-kf, refine with LM
  5. chain: T_w<-cur = T_w<-kf  @ inv(T_cur<-kf)
  6. make a new keyframe when tracking weakens or the camera moved far

Poses are 4x4 camera-to-world matrices in the camera's optical frame
(x right, y down, z forward), the same convention as TUM ground truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .rgbd_io import Intrinsics


@dataclass
class VOConfig:
    n_features: int = 1000
    scale_factor: float = 1.2
    n_levels: int = 8
    fast_threshold: int = 20
    ratio: float = 0.8              # Lowe ratio test
    min_depth: float = 0.1
    max_depth: float = 6.0          # ignore far, noisy depth
    ransac_iters: int = 200
    reproj_px: float = 2.0
    min_inliers: int = 30
    kf_min_inliers: int = 150       # new keyframe below this
    kf_min_ratio: float = 0.55      # ... or below this share of the keyframe's points
    kf_max_trans: float = 0.25      # m
    kf_max_rot_deg: float = 12.0
    max_step_trans: float = 0.3     # m per frame, reject implausible jumps


@dataclass
class Keyframe:
    T_wc: np.ndarray
    kps: list
    desc: np.ndarray
    pts3d: np.ndarray               # (N,3) in keyframe camera frame, nan if no depth
    n_valid: int
    id: int = 0


@dataclass
class TrackResult:
    T_wc: np.ndarray
    ok: bool
    inliers: int = 0
    new_keyframe: bool = False
    status: str = ""


def _to_T(rvec, tvec):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.ravel()
    return T


def _angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


class RgbdVO:
    def __init__(self, K: Intrinsics, cfg: VOConfig | None = None, T_init: np.ndarray | None = None):
        self.K = K
        self.Kmat = K.K
        self.cfg = cfg or VOConfig()
        c = self.cfg
        self.orb = cv2.ORB_create(nfeatures=c.n_features, scaleFactor=c.scale_factor, nlevels=c.n_levels,
                                  edgeThreshold=31, firstLevel=0, WTA_K=2,
                                  scoreType=cv2.ORB_HARRIS_SCORE, patchSize=31, fastThreshold=c.fast_threshold)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.T_wc = np.eye(4) if T_init is None else T_init.copy()
        self.kf: Keyframe | None = None
        self.keyframes: list[Keyframe] = []
        self._last_T = self.T_wc.copy()
        self._velocity = np.eye(4)      # last inter-frame motion, for constant-velocity recovery
        self._last = None               # (kps, desc, pts3d) of previous frame
        self.n_lost = 0

    # ------------------------------------------------------------------ features
    def _features(self, rgb, depth):
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY) if rgb.ndim == 3 else rgb
        kps, desc = self.orb.detectAndCompute(gray, None)
        if desc is None:
            return [], None, np.zeros((0, 3))
        uv = np.array([k.pt for k in kps])
        ui = np.clip(uv[:, 0].round().astype(int), 0, depth.shape[1] - 1)
        vi = np.clip(uv[:, 1].round().astype(int), 0, depth.shape[0] - 1)
        z = depth[vi, ui].astype(float)
        bad = (z < self.cfg.min_depth) | (z > self.cfg.max_depth) | ~np.isfinite(z)
        x = (uv[:, 0] - self.K.cx) * z / self.K.fx
        y = (uv[:, 1] - self.K.cy) * z / self.K.fy
        pts = np.stack([x, y, z], 1)
        pts[bad] = np.nan
        return kps, desc, pts

    def _match(self, d_ref, d_cur):
        good = []
        for pair in self.matcher.knnMatch(d_ref, d_cur, k=2):
            if len(pair) == 2 and pair[0].distance < self.cfg.ratio * pair[1].distance:
                good.append(pair[0])
        return good

    def _pnp(self, ref_pts3d, ref_desc, kps, desc, T_guess_cur_ref):
        """Return (T_cur<-ref, n_inliers) or (None, n)."""
        m = self._match(ref_desc, desc)
        obj = np.array([ref_pts3d[g.queryIdx] for g in m]).reshape(-1, 3)
        img = np.array([kps[g.trainIdx].pt for g in m]).reshape(-1, 2)
        ok = np.isfinite(obj).all(1)
        obj, img = obj[ok], img[ok]
        if len(obj) < self.cfg.min_inliers:
            return None, len(obj)
        rv0 = cv2.Rodrigues(T_guess_cur_ref[:3, :3])[0]
        tv0 = T_guess_cur_ref[:3, 3].reshape(3, 1).copy()
        okp, rv, tv, inl = cv2.solvePnPRansac(obj, img, self.Kmat, None, rv0.copy(), tv0, True,
                                              self.cfg.ransac_iters, self.cfg.reproj_px, 0.999,
                                              flags=cv2.SOLVEPNP_ITERATIVE)
        if not okp or inl is None or len(inl) < self.cfg.min_inliers:
            return None, 0 if inl is None else len(inl)
        inl = inl.ravel()
        rv, tv = cv2.solvePnPRefineLM(obj[inl], img[inl], self.Kmat, None, rv, tv)
        return _to_T(rv, tv), len(inl)

    # ------------------------------------------------------------------ main API
    def _make_kf(self, kps, desc, pts):
        kf = Keyframe(self.T_wc.copy(), kps, desc, pts, int(np.isfinite(pts).all(1).sum()), len(self.keyframes))
        self.kf = kf
        self.keyframes.append(kf)

    def track(self, rgb, depth) -> TrackResult:
        kps, desc, pts = self._features(rgb, depth)
        if self.kf is None:
            if desc is None or len(kps) < self.cfg.min_inliers:
                return TrackResult(self.T_wc.copy(), False, status="no features")
            self._make_kf(kps, desc, pts)
            self._last = (kps, desc, pts)
            return TrackResult(self.T_wc.copy(), True, new_keyframe=True, status="init")

        T_pred = self.T_wc @ self._velocity                     # constant velocity guess
        status, new_kf = "kf", False
        T_cur_kf, n_inl = (None, 0)
        if desc is not None and len(kps) >= self.cfg.min_inliers:
            T_cur_kf, n_inl = self._pnp(self.kf.pts3d, self.kf.desc, kps, desc,
                                        np.linalg.inv(T_pred) @ self.kf.T_wc)
            if T_cur_kf is None and self._last is not None:     # fall back to previous frame
                T_cur_prev, n_inl = self._pnp(self._last[2], self._last[1], kps, desc,
                                              np.linalg.inv(self._velocity))
                if T_cur_prev is not None:
                    T_cur_kf = T_cur_prev @ np.linalg.inv(self._last_T) @ self.kf.T_wc
                    status, new_kf = "prev", True

        if T_cur_kf is not None:
            T_new = self.kf.T_wc @ np.linalg.inv(T_cur_kf)
            step = np.linalg.norm(T_new[:3, 3] - self.T_wc[:3, 3])
            if step > self.cfg.max_step_trans:                  # implausible jump
                T_cur_kf = None
                status = "jump rejected"
        if T_cur_kf is None:
            # coast on constant velocity and re-anchor instead of dropping the frame
            self.n_lost += 1
            self._velocity = np.linalg.inv(self.T_wc) @ T_pred
            self.T_wc = T_pred
            if desc is not None and len(kps) >= self.cfg.min_inliers:
                self._make_kf(kps, desc, pts)
            self._last, self._last_T = (kps, desc, pts), self.T_wc.copy()
            return TrackResult(self.T_wc.copy(), False, n_inl, True, status or "lost")

        self._velocity = np.linalg.inv(self.T_wc) @ T_new
        self.T_wc = T_new
        rel = np.linalg.inv(self.kf.T_wc) @ self.T_wc
        if (new_kf or n_inl < self.cfg.kf_min_inliers or n_inl < self.cfg.kf_min_ratio * self.kf.n_valid * 0.5
                or np.linalg.norm(rel[:3, 3]) > self.cfg.kf_max_trans or _angle_deg(rel[:3, :3]) > self.cfg.kf_max_rot_deg):
            self._make_kf(kps, desc, pts)
            new_kf = True
        self._last, self._last_T = (kps, desc, pts), self.T_wc.copy()
        return TrackResult(self.T_wc.copy(), True, n_inl, new_kf, status)
