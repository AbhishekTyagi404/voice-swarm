"""Main demo: speak or type commands, watch Crazyflies respond in PyBullet.

  python scripts/voice_demo.py                      # PyBullet GUI, type commands in the terminal
  python scripts/voice_demo.py --voice              # press Enter (empty line) to speak for 4 s
  python scripts/voice_demo.py --script             # run the scripted meeting demo
  python scripts/voice_demo.py --backend kinematic  # no PyBullet needed (matplotlib view)
  python scripts/voice_demo.py --parser rules       # offline, no API key
  python scripts/voice_demo.py --serve 8765         # accept commands from Vision Pro / voice_client.py
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from swarm_core.parsers import make_parser          # noqa: E402
from swarm_core.runner import CommandWorker, SwarmRunner  # noqa: E402
from swarm_core.schema import Arena                 # noqa: E402

SCRIPT = [
    ("form a circle", 8),
    ("create a V formation", 8),
    ("fly in a circle around the room", 14),
    ("now form a line in the middle", 8),
    ("drones 0 to 2 form a triangle then rotate 45 degrees", 9),
    ("form a grid and then make it bigger", 9),
    ("land", 4),
]


def make(backend, arena, gui, seed):
    if backend == "pybullet":
        from sims.pybullet_backend import PyBulletBackend
        return PyBulletBackend(arena, gui=gui, seed=seed)
    from sims.backends import SimBackend
    return SimBackend(arena=arena, seed=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=6)
    ap.add_argument("--backend", default="pybullet", choices=["pybullet", "kinematic"])
    ap.add_argument("--parser", default="auto", choices=["auto", "llm", "local", "rules"])
    ap.add_argument("--voice", action="store_true")
    ap.add_argument("--script", action="store_true")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--serve", type=int, default=0, metavar="PORT",
                    help="accept commands over HTTP (Vision Pro app / voice_client.py), e.g. 8765")
    args = ap.parse_args()

    arena = Arena()
    # Load Whisper BEFORE PyBullet: on Windows both use the OpenMP runtime (vcomp140.dll); if PyBullet
    # loads an older copy first, ctranslate2.dll fails with 'entry point _vcomp_barrier not found'.
    listener = None
    if args.voice:
        from voice.whisper_listener import WhisperListener
        listener = WhisperListener()
    backend = make(args.backend, arena, not args.headless, args.seed)
    runner = SwarmRunner(backend, args.n, arena)
    dt = getattr(backend, "dt", 1 / 50)
    worker = CommandWorker(make_parser(args.parser, arena), args.n, arena, runner.state)
    print(f"parser: {worker.parser.name} | backend: {args.backend} | drones: {args.n}")

    view = None
    if args.backend == "kinematic" and not args.headless:
        view = _KinematicView(arena, runner)

    if args.script:
        for text, secs in SCRIPT:
            print(f"\n>>> {text}")
            runner.submit(worker.parse_now(text))
            for _ in range(int(secs / dt)):
                runner.step(dt)
                if view:
                    view.draw(dt)
        _report(runner)
        backend.shutdown()
        return

    if args.serve:
        from swarm_core.command_server import start_server
        start_server(worker, runner.state, port=args.serve)


    def read_input():
        while True:
            try:
                line = input("command (Enter = speak) > " if listener else "command > ").strip()
            except EOFError:  # no terminal (e.g. running as a pure --serve server)
                return
            if line in ("q", "quit", "exit"):
                os._exit(0)
            if not line and listener:
                line = listener.listen()
            if line:
                worker.submit(line)
    threading.Thread(target=read_input, daemon=True).start()

    try:
        while True:
            while not worker.plan_q.empty():
                runner.submit(worker.plan_q.get())
            runner.step(dt)
            if view:
                view.draw(dt)
            elif args.backend == "kinematic":
                time.sleep(dt)
    except KeyboardInterrupt:
        pass
    finally:
        _report(runner)
        backend.shutdown()


def _report(runner):
    m = runner.metrics
    print(f"\nmin distance {m.min_dist:.3f} m | collision ticks {m.collisions} | out-of-room ticks {m.out_of_bounds}")


class _KinematicView:
    def __init__(self, arena, runner):
        import matplotlib.pyplot as plt
        self.plt = plt
        self.runner = runner
        fig, self.ax = plt.subplots(figsize=(6, 6))
        self.ax.set_xlim(arena.xmin, arena.xmax)
        self.ax.set_ylim(arena.ymin, arena.ymax)
        self.ax.set_aspect("equal")
        self.ax.grid(alpha=0.3)
        self.sc = self.ax.scatter(runner.pos[:, 0], runner.pos[:, 1], s=120, c=range(runner.n), cmap="tab10")
        self.k = 0

    def draw(self, dt):
        self.k += 1
        if self.k % 2:
            return
        self.sc.set_offsets(self.runner.pos)
        self.ax.set_title(self.runner.planner.label)
        self.plt.pause(dt)


if __name__ == "__main__":
    main()
