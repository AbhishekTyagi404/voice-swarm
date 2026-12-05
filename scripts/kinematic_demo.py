"""Headless scripted demo: runs a sequence of commands and saves a GIF + safety metrics.

  python demo.py                          # rule parser, saves demo.gif
  python demo.py --parser llm --out llm_demo.gif
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import json

import numpy as np

from sims.backends import SimBackend
from swarm_core.parsers import make_parser
from swarm_core.planner import SwarmPlanner
from swarm_core.schema import Arena, validate_plan

SCRIPT = [
    ("form a circle", 7),
    ("create a V formation", 7),
    ("fly in a circle around the room", 12),
    ("now form a line in the middle", 7),
    ("drones 0 to 2 form a triangle then rotate 45 degrees", 8),
    ("form a grid and then make it bigger", 8),
    ("land", 2),
]


def run(parser_kind="rules", n=6, out="docs/demo_2d.gif", fps=20, noise=0.0, seed=1):
    arena = Arena()
    backend = SimBackend(noise_std=noise, seed=seed, arena=arena)
    pos = backend.setup(n)
    planner = SwarmPlanner(n, arena)
    parser = make_parser(parser_kind, arena)
    dt = 1 / 50
    frames, captions, min_d, log = [], [], np.inf, []
    for text, secs in SCRIPT:
        raw = parser.parse(text, n, {"positions": pos.round(2).tolist(), "current_behavior": planner.label})
        plan = validate_plan(raw, n, arena)
        log.append({"command": text, "plan": plan.actions, "warnings": plan.warnings})
        planner.submit(plan, pos)
        for k in range(int(secs / dt)):
            pos = backend.get_positions()
            v = planner.step(pos, dt)
            backend.send_velocities(v, dt)
            active = ~planner.landed
            if active.sum() > 1:
                P = pos[active]
                D = np.linalg.norm(P[:, None] - P[None], axis=-1) + np.eye(len(P)) * 1e9
                min_d = min(min_d, D.min())
            if k % int(1 / (fps * dt)) == 0:
                frames.append(pos.copy())
                captions.append((text, planner.label, planner.slots.copy()))
    print(json.dumps(log, indent=1))
    print(f"min inter-drone distance over run: {min_d:.3f} m")
    if out:
        _render(frames, captions, arena, out, fps, parser.name)
    return min_d, log


def _render(frames, captions, arena, out, fps, pname):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    n = len(frames[0])
    fig, ax = plt.subplots(figsize=(5, 5.4), dpi=90)
    ax.set_xlim(arena.xmin, arena.xmax)
    ax.set_ylim(arena.ymin, arena.ymax)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    trail_len = 25
    trails = [ax.plot([], [], "-", lw=1, alpha=0.4, color=plt.cm.tab10(i))[0] for i in range(n)]
    tgt = ax.scatter([], [], s=40, marker="x", c="gray", zorder=2)
    scat = ax.scatter(frames[0][:, 0], frames[0][:, 1], s=110, c=[plt.cm.tab10(i) for i in range(n)], zorder=3)
    txt = [ax.text(0, 0, str(i), fontsize=7, ha="center", va="center", color="w", zorder=4) for i in range(n)]
    title = ax.set_title("", fontsize=10)

    def upd(k):
        P = frames[k]
        scat.set_offsets(P)
        cmd, label, slots = captions[k]
        tgt.set_offsets(slots)
        for i in range(n):
            h = np.array([f[i] for f in frames[max(0, k - trail_len):k + 1]])
            trails[i].set_data(h[:, 0], h[:, 1])
            txt[i].set_position(P[i])
        title.set_text(f'"{cmd}"\n[{pname}] -> {label}')
        return [scat, tgt, title, *trails, *txt]

    FuncAnimation(fig, upd, frames=len(frames), blit=False).save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parser", default="rules", choices=["auto", "llm", "local", "rules"])
    ap.add_argument("-n", type=int, default=6)
    ap.add_argument("--out", default="docs/demo_2d.gif")
    ap.add_argument("--noise", type=float, default=0.0)
    a = ap.parse_args()
    run(a.parser, a.n, a.out, noise=a.noise)
