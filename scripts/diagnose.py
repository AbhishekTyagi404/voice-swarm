"""Replay one acceptance-test seed and record what happened during the closest approach.

  python scripts/diagnose.py --seed 4 --backend pybullet

Writes eval/diag_seed<N>.npz (full trajectories) and eval/diag_seed<N>.png (top-down paths
of the worst command, planned target slots, closest pair highlighted) and prints a summary.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.acceptance_test import COMMANDS          # noqa: E402
from swarm_core.parsers import RuleParser             # noqa: E402
from swarm_core.runner import CommandWorker, SwarmRunner  # noqa: E402
from swarm_core.schema import Arena                   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--backend", default="pybullet", choices=["pybullet", "kinematic"])
    ap.add_argument("-n", type=int, default=6)
    a = ap.parse_args()

    arena = Arena()
    if a.backend == "pybullet":
        from sims.pybullet_backend import PyBulletBackend
        backend = PyBulletBackend(arena, gui=False, seed=a.seed, realtime=False)
    else:
        from sims.backends import SimBackend
        backend = SimBackend(arena=arena, seed=a.seed)
    runner = SwarmRunner(backend, a.n, arena)
    dt = getattr(backend, "dt", 1 / 50)
    worker = CommandWorker(RuleParser(arena), a.n, arena, runner.state, verbose=False)

    rec = []  # per command: dict with arrays
    for text, max_s, must_converge in COMMANDS:
        plan = worker.parse_now(text)
        start = runner.pos.copy()
        runner.submit(plan)
        P, Z, RPY, V, slots_hist = [], [], [], [], []
        t = 0.0
        while t < max_s:
            runner.step(dt)
            t += dt
            P.append(runner.pos.copy())
            if hasattr(backend, "positions3d"):
                Z.append(backend.positions3d()[:, 2].copy())
                RPY.append(np.array(backend.obs[:, 7:10]))     # roll, pitch, yaw
                V.append(np.array(backend.obs[:, 10:13]))      # velocity
            slots_hist.append(None if runner.planner.slots is None else runner.planner.slots.copy())
            if must_converge and runner.converged():
                break
        P = np.array(P)
        D = np.linalg.norm(P[:, :, None] - P[:, None], axis=-1) + np.eye(a.n)[None] * 9
        k = int(D.reshape(len(P), -1).min(1).argmin())
        i, j = np.unravel_index(D[k].argmin(), D[k].shape)
        rec.append(dict(text=text, plan=plan.actions, start=start, P=P, Z=np.array(Z), RPY=np.array(RPY),
                        V=np.array(V), slots=runner.planner.slots.copy(), min=float(D[k].min()),
                        k=k, pair=(int(i), int(j)), t=k * dt))
    backend.shutdown()

    worst = min(rec, key=lambda r: r["min"])
    i, j = worst["pair"]
    k = worst["k"]
    print(f"\nseed {a.seed} ({a.backend}) worst command: {worst['text']!r}")
    print(f"  plan: {worst['plan']}")
    print(f"  closest: drones {i} & {j}, {worst['min']:.3f} m at t={worst['t']:.2f}s")
    print(f"  start xy  {i}: {np.round(worst['start'][i], 2)}  {j}: {np.round(worst['start'][j], 2)}")
    print(f"  goal  xy  {i}: {np.round(worst['slots'][i], 2)}  {j}: {np.round(worst['slots'][j], 2)}")
    print(f"  at closest xy {i}: {np.round(worst['P'][k, i], 2)}  {j}: {np.round(worst['P'][k, j], 2)}")
    if len(worst["Z"]):
        print(f"  z at closest  {i}: {worst['Z'][k, i]:.2f}  {j}: {worst['Z'][k, j]:.2f}  "
              f"(min z over command: {worst['Z'].min():.2f})")
        print(f"  max |roll|,|pitch| over command (deg): "
              f"{np.degrees(np.abs(worst['RPY'][:, :, :2]).max()):.1f}")
        print(f"  max speed over command (m/s): {np.linalg.norm(worst['V'], axis=-1).max():.2f}")
    for r in rec:
        flag = "  <-- worst" if r is worst else ""
        print(f"  {r['min']:.3f} m  {r['text']}{flag}")

    os.makedirs("eval", exist_ok=True)
    np.savez(f"eval/diag_seed{a.seed}.npz", P=worst["P"], Z=worst["Z"], RPY=worst["RPY"], V=worst["V"],
             start=worst["start"], slots=worst["slots"], pair=worst["pair"], k=worst["k"])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 6), dpi=110)
        for d in range(a.n):
            lw = 2.5 if d in (i, j) else 1
            ax.plot(worst["P"][:, d, 0], worst["P"][:, d, 1], lw=lw, label=f"drone {d}")
            ax.plot(*worst["start"][d], "o", color=ax.lines[-1].get_color())
            ax.plot(*worst["slots"][d], "x", color=ax.lines[-1].get_color(), ms=10, mew=2)
        ax.plot(*worst["P"][k, [i, j]].T, "k--", lw=1)
        ax.set_title(f"seed {a.seed}: '{worst['text']}'  closest {worst['min']:.3f} m ({i},{j})", fontsize=9)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.savefig(f"eval/diag_seed{a.seed}.png", bbox_inches="tight")
        print(f"\nsaved eval/diag_seed{a.seed}.png and .npz")
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
