"""Deterministic planner: turns a validated Plan into per-drone setpoints every tick.

Pipeline per action:
  formation -> build slots -> enforce min spacing -> optimal assignment
               (Hungarian, scipy.linear_sum_assignment) -> go-to with speed limit
  orbit     -> moving setpoints on a circle (feed-forward + P correction)
  move/rotate/scale -> transform the current slot set, then go-to
A pairwise repulsion term is added on top as a last-line collision guard.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from swarm_core.formations import fit_spacing, _rot
from swarm_core.schema import Arena, Plan


class SwarmPlanner:
    def __init__(self, n, arena: Arena, kp=1.5, safety_radius=None, k_rep=0.6):
        self.n = n
        self.arena = arena
        self.kp = kp
        # repulsion must act only *inside* the formation spacing, or it fights the formation
        self.safety_radius = safety_radius if safety_radius is not None else 0.4 * arena.min_sep
        self.k_rep = k_rep
        self.queue: list[dict] = []
        self.active: dict | None = None
        self.slots = None          # (n,2) target per drone, or None = hover in place
        self.orbit = None          # dict when orbiting
        self.t_action = 0.0
        self.landed = np.zeros(n, bool)
        self.label = "hover"

    # ---------- command intake ----------
    def submit(self, plan: Plan, positions):
        """New command preempts whatever is running (operator always wins)."""
        self.queue = list(plan.actions)
        self.active = None
        self.orbit = None
        if self.slots is None:
            self.slots = positions.copy()
        self._next(positions)

    def _ids(self, a):
        return list(range(self.n)) if a.get("drones", "all") == "all" else list(a["drones"])

    def _next(self, positions):
        self.orbit = None
        if not self.queue:
            self.active = None
            return
        a = self.queue.pop(0)
        self.active = a
        self.t_action = 0.0
        ids = self._ids(a)
        t = a["type"]
        P = positions[ids]
        cur_c = self.slots[ids].mean(axis=0)
        if t == "formation":
            c = np.array(a.get("center", cur_c))
            size = a.get("size", 0.25 * len(ids) ** 0.5 + 0.5)
            size = min(size, self.arena.max_radius)
            shape, _ = fit_spacing(a["shape"], len(ids), size, a.get("heading_deg", 0.0),
                                   a.get("points"), self.arena.min_sep)
            goals = self._fit_in_arena(shape + c)
            if "center" not in a:
                goals = self._clear_of_others(ids, goals)
            self._assign(ids, P, goals)
            self.label = f"{a['shape']} formation"
        elif t == "move":
            delta = (np.array(a["to"]) - cur_c) if "to" in a else np.array([a.get("dx", 0.0), a.get("dy", 0.0)])
            self.slots[ids] = self._fit_in_arena(self.slots[ids] + delta)
            self.label = f"move ({delta[0]:+.1f}, {delta[1]:+.1f}) m"
        elif t == "rotate":
            R = _rot(np.deg2rad(a["angle_deg"]))
            self.slots[ids] = self._fit_in_arena((self.slots[ids] - cur_c) @ R.T + cur_c)
            self.label = f"rotate {a['angle_deg']:+.0f} deg"
        elif t == "scale":
            new = (self.slots[ids] - cur_c) * a["factor"] + cur_c
            self.slots[ids] = self._fit_in_arena(new)
            self.label = f"scale x{a['factor']:.2f}"
        elif t == "orbit":
            c = np.array(a.get("center", self.arena.center))
            sign = 1.0 if a["direction"] == "ccw" else -1.0
            if a.get("keep_formation"):
                rel = self.slots[ids] - c
                radius = np.linalg.norm(rel, axis=1).max() or 0.5
                omega = sign * a["speed"] / max(radius, 0.3)
                self.orbit = dict(ids=ids, c=c, rel=rel, omega=omega, rigid=True)
            else:
                r = a.get("radius", self.arena.max_radius * 0.8)
                k = len(ids)
                # minimum radius so neighbours on the circle keep min_sep
                r = max(r, self.arena.min_sep / (2 * np.sin(np.pi / k)) if k > 1 else r)
                # assign drones to evenly spaced phases on the circle
                phases = np.linspace(0, 2 * np.pi, k, endpoint=False)
                ring = c + r * np.c_[np.cos(phases), np.sin(phases)]
                rows, cols = linear_sum_assignment(np.linalg.norm(P[:, None] - ring[None], axis=-1))
                ph = np.empty(k)
                ph[rows] = phases[cols]
                self.orbit = dict(ids=ids, c=c, r=r, phase=ph, omega=sign * a["speed"] / r, rigid=False)
            self.label = f"orbit {a['direction']} @ {a['speed']:.2f} m/s"
        elif t == "hold":
            self.label = "hold"
        elif t == "land":
            self.landed[ids] = True
            self.label = "land"
        elif t == "takeoff":
            self.landed[ids] = False
            self.label = "takeoff"
        elif t == "clarify":
            self.label = "waiting for clarification"
            self.active = None

    def _fit_in_arena(self, pts):
        """Shift (not squash) a slot set so it fits; shrink only if it is bigger than the room."""
        a = self.arena
        lo = np.array([a.xmin + a.margin, a.ymin + a.margin])
        hi = np.array([a.xmax - a.margin, a.ymax - a.margin])
        span = pts.max(0) - pts.min(0)
        room = hi - lo
        s = min(1.0, *(room / np.maximum(span, 1e-9)))
        c = pts.mean(0)
        pts = (pts - c) * s + c
        shift = np.maximum(lo - pts.min(0), 0) - np.maximum(pts.max(0) - hi, 0)
        return pts + shift

    def _clear_of_others(self, ids, goals):
        """Sub-group formations: slide the shape away from drones not in the group until no slot overlaps."""
        others = [k for k in range(self.n) if k not in ids and not self.landed[k]]
        if not others:
            return goals
        O = self.slots[others]
        away = goals.mean(0) - O.mean(0)
        if np.linalg.norm(away) < 1e-6:
            away = np.array([1.0, 0.0])
        away /= np.linalg.norm(away)
        best = goals
        for step in np.arange(0, 4.01, 0.2):
            for sgn in (1, -1):
                cand = self._fit_in_arena(goals + sgn * step * away)
                d = np.linalg.norm(cand[:, None] - O[None], axis=-1).min()
                if d >= self.arena.min_sep:
                    return cand
            # also try the perpendicular direction
            perp = np.array([-away[1], away[0]])
            cand = self._fit_in_arena(goals + step * perp)
            if np.linalg.norm(cand[:, None] - O[None], axis=-1).min() >= self.arena.min_sep:
                return cand
        return best

    def _assign(self, ids, P, goals):
        """Minimise sum of squared travel distance (CAPT-style: straight lines don't cross)."""
        cost = ((P[:, None] - goals[None]) ** 2).sum(-1)
        rows, cols = linear_sum_assignment(cost)
        for r, cidx in zip(rows, cols):
            self.slots[ids[r]] = goals[cidx]

    # ---------- control loop ----------
    def step(self, positions, dt):
        if self.slots is None:
            self.slots = positions.copy()
        self.t_action += dt
        target = self.slots.copy()
        ff = np.zeros_like(positions)
        if self.orbit:
            o = self.orbit
            ids = o["ids"]
            th = o["omega"] * self.t_action
            if o["rigid"]:
                R = _rot(th)
                pts = o["rel"] @ R.T + o["c"]
                vel = (o["rel"] @ _rot(th + np.pi / 2).T) * o["omega"]
            else:
                ang = o["phase"] + th
                pts = o["c"] + o["r"] * np.c_[np.cos(ang), np.sin(ang)]
                vel = o["r"] * o["omega"] * np.c_[-np.sin(ang), np.cos(ang)]
            # ramp in: first fly to the ring, then start feed-forward
            ramp = min(1.0, self.t_action / 2.0)
            target[ids] = pts
            ff[ids] = vel * ramp
            self.slots[ids] = pts

        # CAPT-style synchronisation: scale every drone's tracking velocity by the SAME factor so
        # all drones move proportionally along their straight lines and arrive together.
        # (Per-drone clipping breaks this and lets assigned paths come close mid-transition.)
        v_track = self.kp * (target - positions)
        vmax_track = np.linalg.norm(v_track, axis=1).max()
        if vmax_track > self.arena.vmax:
            v_track *= self.arena.vmax / vmax_track
        v = v_track + ff
        # pairwise repulsion (last-line collision guard)
        d = positions[:, None] - positions[None]
        dist = np.linalg.norm(d, axis=-1) + np.eye(self.n) * 1e9
        close = dist < 2 * self.safety_radius
        if close.any():
            push = (d / dist[..., None] ** 2) * close[..., None]
            v += self.k_rep * push.sum(1)
        speed = np.linalg.norm(v, axis=1, keepdims=True)
        v = np.where(speed > self.arena.vmax, v / speed * self.arena.vmax, v)
        v[self.landed] = 0.0

        # action completion
        a = self.active
        if a is not None:
            err = np.linalg.norm(target - positions, axis=1).max()
            dur = a.get("duration_s")
            if a["type"] in ("orbit", "hold"):
                if dur is not None and self.t_action >= dur:
                    self._next(positions)
            elif a["type"] in ("land", "takeoff") or err < 0.05:
                self._next(positions)
        return v
