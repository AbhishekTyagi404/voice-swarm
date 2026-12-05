"""Interactive app: type (or speak) commands, watch the swarm respond.

  python app.py                    # rule parser if no API key, sim backend
  python app.py --parser llm       # Claude (needs ANTHROPIC_API_KEY)
  python app.py --voice            # press 'v' in the plot window to speak
  python app.py -n 8 --noise 0.01  # 8 drones, 1 cm mocap noise

Threading layout (same idea as the SLAM codebase's producer/consumer queues):
  input thread  -> text -> parser (slow, ~1 s for an LLM) -> validated Plan -> plan_queue
  control loop  (fixed 50 Hz) -> drains plan_queue -> planner.step -> backend
The control loop never waits on the LLM, so the drones keep flying while a command is parsed.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import queue
import threading
import time

import numpy as np

from sims.backends import make_backend
from swarm_core.parsers import make_parser
from swarm_core.planner import SwarmPlanner
from swarm_core.schema import Arena, PlanError, validate_plan


def swarm_state(planner, pos):
    return {"positions": np.round(pos, 2).tolist(), "current_behavior": planner.label,
            "centroid": np.round(pos.mean(0), 2).tolist()}


class CommandWorker:
    """Consumes raw text, produces validated plans. Runs off the control thread."""

    def __init__(self, parser, n, arena, get_state):
        self.parser, self.n, self.arena, self.get_state = parser, n, arena, get_state
        self.text_q: queue.Queue[str] = queue.Queue()
        self.plan_q: queue.Queue = queue.Queue()
        self.log: list[str] = []
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, text):
        self.text_q.put(text)

    def _run(self):
        while True:
            text = self.text_q.get()
            t0 = time.time()
            try:
                raw = self.parser.parse(text, self.n, self.get_state())
                plan = validate_plan(raw, self.n, self.arena)
                plan.source = self.parser.name
                self.plan_q.put(plan)
                msg = f"[{self.parser.name} {time.time() - t0:.2f}s] {text!r} -> {plan.spoken_reply}"
                for w in plan.warnings:
                    msg += f"\n   warning: {w}"
                if plan.actions[0]["type"] == "clarify":
                    msg += f"\n   clarify: {plan.actions[0].get('question', '')}"
            except PlanError as e:
                msg = f"[rejected] {text!r}: {e}  (drones keep current behavior)"
            except Exception as e:  # network/API errors must never touch the drones
                msg = f"[error] {text!r}: {e}"
            print(msg)
            self.log.append(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=6)
    ap.add_argument("--parser", default="auto", choices=["auto", "llm", "local", "rules"])
    ap.add_argument("--backend", default="sim", choices=["sim", "crazyswarm"])
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--voice", action="store_true")
    ap.add_argument("--hz", type=float, default=50)
    args = ap.parse_args()

    import matplotlib.pyplot as plt
    from matplotlib.widgets import TextBox

    arena = Arena()
    kw = {"noise_std": args.noise} if args.backend == "sim" else {}
    backend = make_backend(args.backend, arena, **kw)
    pos = backend.setup(args.n)
    planner = SwarmPlanner(args.n, arena)
    shared = {"pos": pos}
    worker = CommandWorker(make_parser(args.parser, arena), args.n, arena,
                           lambda: swarm_state(planner, shared["pos"]))
    listener = None
    if args.voice:
        from voice import WhisperListener
        listener = WhisperListener()

    fig, ax = plt.subplots(figsize=(7, 7.6))
    plt.subplots_adjust(bottom=0.14)
    ax.set_xlim(arena.xmin, arena.xmax)
    ax.set_ylim(arena.ymin, arena.ymax)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    scat = ax.scatter(pos[:, 0], pos[:, 1], s=120, c=np.arange(args.n), cmap="tab10", zorder=3)
    tgt = ax.scatter([], [], s=60, marker="x", c="gray", zorder=2)
    labels = [ax.text(*p, str(i), fontsize=8, ha="center", va="center", color="w", zorder=4) for i, p in enumerate(pos)]
    title = ax.set_title(f"{worker.parser.name} parser - type a command below")
    box = TextBox(plt.axes([0.12, 0.03, 0.78, 0.05]), "Cmd ")

    def on_submit(text):
        if text.strip():
            worker.submit(text)
            box.set_val("")
    box.on_submit(on_submit)

    def on_key(ev):
        if ev.key == "v" and listener:
            threading.Thread(target=lambda: worker.submit(listener.listen()), daemon=True).start()
    fig.canvas.mpl_connect("key_press_event", on_key)

    dt = 1.0 / args.hz
    try:
        while plt.fignum_exists(fig.number):
            t0 = time.time()
            while not worker.plan_q.empty():
                planner.submit(worker.plan_q.get(), shared["pos"])
            pos = backend.get_positions()
            shared["pos"] = pos
            v = planner.step(pos, dt)
            backend.send_velocities(v, dt)
            scat.set_offsets(pos)
            if planner.slots is not None:
                tgt.set_offsets(planner.slots)
            for lab, p in zip(labels, pos):
                lab.set_position(p)
            title.set_text(f"[{worker.parser.name}] {planner.label}")
            plt.pause(max(0.001, dt - (time.time() - t0)))
    finally:
        backend.shutdown()


if __name__ == "__main__":
    main()
