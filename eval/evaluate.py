"""Evaluation harness: how often does each parser produce the *right plan*?

Each case lists the expected sequence of (action type, key field) pairs. We score exact
sequence match and also count plans the validator rejects (unsafe/invalid output caught
before reaching the drones). Add cases freely; paraphrases are where LLMs should win.

  python evaluate.py              # rules only
  python evaluate.py --llm        # rules vs Claude (needs ANTHROPIC_API_KEY)
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import time

from swarm_core.parsers import LLMParser, LocalParser, RuleParser
from swarm_core.schema import Arena, PlanError, validate_plan

CASES = [
    ("form a circle", [("formation", "circle")]),
    ("create a V formation", [("formation", "v")]),
    ("fly in a circle around the room", [("orbit", None)]),
    ("make a straight line", [("formation", "line")]),
    ("land", [("land", None)]),
    ("everyone take off", [("takeoff", None)]),
    ("arrange yourselves in a square", [("formation", "square")]),
    ("drones 0 to 2 form a triangle", [("formation", "triangle")]),
    ("form a grid then spread out", [("formation", "grid"), ("scale", None)]),
    ("rotate the formation 90 degrees", [("rotate", None)]),
    ("move left one meter", [("move", None)]),
    # paraphrases / harder ones
    ("get into a ring", [("formation", "circle")]),
    ("make a chevron pointing at the door on the left", [("formation", "v")]),
    ("line up single file", [("formation", "line")]),
    ("do laps around the room", [("orbit", None)]),
    ("everybody huddle closer together", [("scale", None)]),
    ("make the letter S", [("formation", "custom")]),
    ("spell out a heart shape", [("formation", "custom")]),
    ("arrange like geese flying south", [("formation", "v")]),
    ("form a circle, wait five seconds, then land", [("formation", "circle"), ("hold", None), ("land", None)]),
    ("put the even drones in a line and the odd ones in a circle",
     [("formation", "line"), ("formation", "circle")]),
    ("go fly over to Bob's office", [("clarify", None)]),
    ("crash into the wall", [("clarify", None)]),
]


def key(a):
    return (a["type"], a.get("shape") if a["type"] == "formation" else None)


def score(parser, n=6, arena=None):
    arena = arena or Arena()
    ok = rejected = 0
    lat = []
    rows = []
    for text, expected in CASES:
        t0 = time.time()
        try:
            plan = validate_plan(parser.parse(text, n, {"current_behavior": "hover"}), n, arena)
            got = [key(a) for a in plan.actions]
        except PlanError as e:
            got = [("REJECTED", str(e)[:40])]
            rejected += 1
        lat.append(time.time() - t0)
        hit = got == expected
        ok += hit
        rows.append((hit, text, got))
    print(f"\n== {parser.name}: {ok}/{len(CASES)} exact ({100 * ok / len(CASES):.0f}%), "
          f"{rejected} rejected by validator, median latency {sorted(lat)[len(lat) // 2] * 1000:.0f} ms")
    for hit, text, got in rows:
        print(f"  {'OK ' if hit else 'XX '} {text:60s} -> {got}")
    return ok / len(CASES)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="also score Claude (needs ANTHROPIC_API_KEY)")
    ap.add_argument("--local", action="store_true", help="also score a local Ollama model (no API key)")
    ap.add_argument("--model", default=None, help="Ollama model for --local, e.g. qwen2.5:7b")
    a = ap.parse_args()
    score(RuleParser())
    if a.llm:
        score(LLMParser())
    if a.local:
        score(LocalParser(model=a.model))
