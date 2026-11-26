"""Glue between parser, planner and a backend, plus safety metrics. Used by every script."""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from swarm_core.parsers import RuleParser
from swarm_core.planner import SwarmPlanner
from swarm_core.schema import Arena, PlanError, validate_plan


@dataclass
class Metrics:
    min_dist: float = np.inf
    out_of_bounds: int = 0
    collisions: int = 0          # ticks where some pair < collision_dist
    log: list = field(default_factory=list)


class CommandWorker:
    """Text in, validated plan out, on its own thread. Falls back to rules if the LLM errors."""

    def __init__(self, parser, n, arena, get_state, verbose=True):
        self.parser, self.n, self.arena, self.get_state = parser, n, arena, get_state
        self.fallback = RuleParser(arena) if parser.name != "rules" else None
        self.text_q: queue.Queue = queue.Queue()
        self.plan_q: queue.Queue = queue.Queue()
        self.verbose = verbose
        self.busy = False
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, text):
        self.busy = True
        self.text_q.put(text)

    def parse_now(self, text):
        """Synchronous variant used by scripted tests."""
        return self._parse(text)

    def _parse(self, text):
        t0 = time.time()
        used = self.parser
        try:
            raw = self.parser.parse(text, self.n, self.get_state())
        except Exception as e:  # network / API failure -> rules, never crash the loop
            if not self.fallback:
                raise
            if self.verbose:
                print(f"[warn] {self.parser.name} failed ({e}); using rule fallback")
            used = self.fallback
            raw = used.parse(text, self.n, self.get_state())
        plan = validate_plan(raw, self.n, self.arena)
        plan.source = used.name
        if self.verbose:
            print(f"[{used.name} {time.time() - t0:.2f}s] {text!r} -> {plan.spoken_reply}")
            for w in plan.warnings:
                print("   warning:", w)
        return plan

    def _run(self):
        while True:
            text = self.text_q.get()
            try:
                self.plan_q.put(self._parse(text))
            except PlanError as e:
                print(f"[rejected] {text!r}: {e} (drones keep current behavior)")
            except Exception as e:
                print(f"[error] {text!r}: {e}")
            self.busy = False


class SwarmRunner:
    def __init__(self, backend, n, arena: Arena | None = None, collision_dist=0.25):
        self.arena = arena or Arena()
        self.backend = backend
        self.n = n
        self.pos = backend.setup(n)
        self.planner = SwarmPlanner(n, self.arena)
        self.collision_dist = collision_dist
        self.metrics = Metrics()
        self._landed_prev = self.planner.landed.copy()

    def state(self):
        return {"positions": np.round(self.pos, 2).tolist(), "current_behavior": self.planner.label,
                "centroid": np.round(self.pos.mean(0), 2).tolist()}

    def submit(self, plan):
        if hasattr(self.backend, "reset_integrators"):
            self.backend.reset_integrators()
        self.planner.submit(plan, self.pos)

    def step(self, dt):
        self.pos = self.backend.get_positions()
        v = self.planner.step(self.pos, dt)
        # propagate land / takeoff to backends that model altitude
        changed = self.planner.landed != self._landed_prev
        if changed.any():
            ids = np.flatnonzero(changed & self.planner.landed).tolist()
            if ids and hasattr(self.backend, "land"):
                self.backend.land(ids)
            ups = np.flatnonzero(changed & ~self.planner.landed).tolist()
            if ups and hasattr(self.backend, "takeoff"):
                self.backend.takeoff(ids=ups)
            self._landed_prev = self.planner.landed.copy()
        self.backend.send_velocities(v, dt)
        if hasattr(self.backend, "visualize"):
            self.backend.visualize(self.planner.label, None if self.planner.orbit else self.planner.slots)
        self._measure()

    def _measure(self):
        a, m = self.arena, self.metrics
        flying = ~self.planner.landed
        P = self.pos[flying]
        if len(P) > 1:
            D = np.linalg.norm(P[:, None] - P[None], axis=-1) + np.eye(len(P)) * 1e9
            d = D.min()
            m.min_dist = min(m.min_dist, d)
            m.collisions += int(d < self.collision_dist)
        out = (self.pos[:, 0] < a.xmin) | (self.pos[:, 0] > a.xmax) | (self.pos[:, 1] < a.ymin) | (self.pos[:, 1] > a.ymax)
        m.out_of_bounds += int(out.any())

    def converged(self, tol=0.08):
        if self.planner.orbit or self.planner.active is not None or self.planner.queue:
            return False
        return float(np.abs(self.pos - self.planner.slots).max()) < tol
