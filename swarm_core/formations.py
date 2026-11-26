"""Shape generators. Each returns an (n, 2) array of slots centred at the origin."""
from __future__ import annotations

import numpy as np


def _rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def circle(n, r):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / 2
    return np.c_[r * np.cos(a), r * np.sin(a)]


def line(n, r):
    # line along y; heading rotates it
    if n == 1:
        return np.zeros((1, 2))
    return np.c_[np.zeros(n), np.linspace(-r, r, n)]


def v_shape(n, r, half_angle_deg=35):
    """Tip at +x (heading direction), arms trailing behind."""
    pts = [(0.0, 0.0)]
    ha = np.deg2rad(half_angle_deg)
    k = 1
    arm_len = r * 2
    per_arm = max(1, (n - 1 + 1) // 2)
    step = arm_len / per_arm
    while len(pts) < n:
        d = step * ((k + 1) // 2)
        side = 1 if k % 2 else -1
        pts.append((-d * np.cos(ha), side * d * np.sin(ha)))
        k += 1
    p = np.array(pts)
    return p - p.mean(axis=0)  # centre on centroid so 'center' means the middle


def grid(n, r):
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    xs = np.linspace(-r, r, cols) if cols > 1 else np.zeros(1)
    ys = np.linspace(-r, r, rows) if rows > 1 else np.zeros(1)
    pts = np.array([(x, y) for y in ys for x in xs])[:n]
    return pts - pts.mean(axis=0)


def polygon_perimeter(n, r, sides):
    """n points evenly spaced along a regular polygon's perimeter."""
    verts = circle(sides, r)
    if sides == 4:
        verts = np.array([[r, r], [-r, r], [-r, -r], [r, -r]])
    seg = np.roll(verts, -1, axis=0) - verts
    lens = np.linalg.norm(seg, axis=1)
    total = lens.sum()
    out = []
    for s in np.linspace(0, total, n, endpoint=False):
        i = 0
        while s > lens[i]:
            s -= lens[i]
            i += 1
        out.append(verts[i] + seg[i] * (s / lens[i]))
    return np.array(out)


def custom(n, r, points):
    """Resample an LLM-provided polyline (normalised coords) to n evenly spaced slots."""
    p = np.asarray(points, float) * r
    if len(p) >= n:
        idx = np.round(np.linspace(0, len(p) - 1, n)).astype(int)
        return p[idx]
    # fewer points than drones: interpolate along the polyline
    seg = np.diff(p, axis=0)
    lens = np.linalg.norm(seg, axis=1)
    if len(p) == 1 or lens.sum() == 0:
        return np.repeat(p[:1], n, axis=0) + circle(n, 0.4)
    cum = np.r_[0, np.cumsum(lens)]
    s = np.linspace(0, cum[-1], n)
    return np.c_[np.interp(s, cum, p[:, 0]), np.interp(s, cum, p[:, 1])]


def make_shape(shape, n, size, heading_deg=0.0, points=None):
    if shape == "circle":
        p = circle(n, size)
    elif shape == "line":
        p = line(n, size)
    elif shape == "v":
        p = v_shape(n, size)
    elif shape == "grid":
        p = grid(n, size)
    elif shape == "square":
        p = polygon_perimeter(n, size, 4)
    elif shape == "triangle":
        p = polygon_perimeter(n, size, 3)
    elif shape == "custom":
        p = custom(n, size, points)
    else:
        raise ValueError(shape)
    return p @ _rot(np.deg2rad(heading_deg)).T


def min_spacing(p):
    if len(p) < 2:
        return np.inf
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    d[np.diag_indices(len(p))] = np.inf
    return d.min()


def fit_spacing(shape, n, size, heading_deg, points, min_sep):
    """Grow the formation until every pair is at least min_sep apart."""
    p = make_shape(shape, n, size, heading_deg, points)
    grown = size
    for _ in range(40):
        if min_spacing(p) >= min_sep:
            break
        grown *= 1.1
        p = make_shape(shape, n, grown, heading_deg, points)
    return p, grown
