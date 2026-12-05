"""Acceptance test: COMMANDS x runs, random starts. Pass = 0 collisions, 0 out-of-room, all formations converge.

  python scripts/acceptance_test.py --backend kinematic --runs 10      # fast, no physics
  python scripts/acceptance_test.py --backend pybullet --runs 10       # the real gate (headless)
  python scripts/acceptance_test.py --parser llm                       # include the LLM
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from swarm_core.parsers import make_parser          # noqa: E402
from swarm_core.runner import CommandWorker, SwarmRunner  # noqa: E402
from swarm_core.schema import Arena, PlanError      # noqa: E402

# (command, max seconds, must converge?)  orbit/hold never "converge"; they run for the time given
COMMANDS = [
    ("form a circle", 15, True),
    ("create a V formation", 15, True),
    ("fly in a circle around the room", 12, False),
    ("form a line", 15, True),
    ("arrange yourselves in a square", 15, True),
    ("form a triangle", 15, True),
    ("form a grid", 15, True),
    ("make it bigger", 15, True),
    ("make it tighter", 15, True),
    ("rotate 90 degrees", 15, True),
    ("move left 1 meter", 15, True),
    ("move forward 1 meter", 15, True),
    ("go to the middle", 15, True),
    ("drones 0 to 2 form a line", 15, True),
    ("drones 3 to 5 form a triangle", 15, True),
    ("form a V pointing left", 15, True),
    ("form a circle then make it bigger", 20, True),
    ("orbit the room clockwise", 10, False),
    ("everyone form a circle in the center", 15, True),
    ("hold", 3, False),
]


def run_once(backend_kind, parser_kind, n, seed, verbose=False):
    arena = Arena()
    if backend_kind == "pybullet":
        from sims.pybullet_backend import PyBulletBackend
        backend = PyBulletBackend(arena, gui=False, seed=seed, realtime=False)
    else:
        from sims.backends import SimBackend
        backend = SimBackend(arena=arena, seed=seed)
    runner = SwarmRunner(backend, n, arena)
    dt = getattr(backend, "dt", 1 / 50)
    worker = CommandWorker(make_parser(parser_kind, arena), n, arena, runner.state, verbose=verbose)
    failures, times, per_cmd = [], [], {}
    for text, max_s, must_converge in COMMANDS:
        before = runner.metrics.min_dist
        runner.metrics.min_dist = np.inf
        try:
            plan = worker.parse_now(text)
        except PlanError as e:
            failures.append(f"{text}: rejected ({e})")
            continue
        runner.submit(plan)
        t = 0.0
        while t < max_s:
            runner.step(dt)
            t += dt
            if must_converge and runner.converged():
                break
        per_cmd[text] = round(float(runner.metrics.min_dist), 3)
        runner.metrics.min_dist = min(before, runner.metrics.min_dist)
        if must_converge:
            if runner.converged():
                times.append(t)
            else:
                failures.append(f"{text}: not converged in {max_s}s")
    backend.shutdown()
    m = runner.metrics
    return {"seed": seed, "failures": failures, "min_dist": round(float(m.min_dist), 3),
            "collision_ticks": m.collisions, "out_of_room_ticks": m.out_of_bounds,
            "closest_commands": sorted(per_cmd.items(), key=lambda kv: kv[1])[:3],
            "median_converge_s": round(sorted(times)[len(times) // 2], 2) if times else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="kinematic", choices=["kinematic", "pybullet"])
    ap.add_argument("--parser", default="rules", choices=["rules", "llm", "local", "auto"])
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("-n", type=int, default=6)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default="eval/acceptance_results.json")
    a = ap.parse_args()
    t0 = time.time()
    results = [run_once(a.backend, a.parser, a.n, seed) for seed in range(a.runs)]
    ok = all(not r["failures"] and r["collision_ticks"] == 0 and r["out_of_room_ticks"] == 0 for r in results)
    for r in results:
        flag = "PASS" if not r["failures"] and r["collision_ticks"] == 0 and r["out_of_room_ticks"] == 0 else "FAIL"
        print(f"{flag} seed={r['seed']} min_dist={r['min_dist']} m collisions={r['collision_ticks']} "
              f"out={r['out_of_room_ticks']} median_converge={r['median_converge_s']} s")
        if flag == "FAIL" or a.verbose:
            print("     closest:", r["closest_commands"])
        for f in r["failures"]:
            print("     -", f)
    print(f"\n{'ALL PASS' if ok else 'FAILURES'}: {len(results)} runs x {len(COMMANDS)} commands "
          f"({a.backend}, {a.parser}) in {time.time() - t0:.0f}s")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"backend": a.backend, "parser": a.parser, "all_pass": ok, "runs": results}, f, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
