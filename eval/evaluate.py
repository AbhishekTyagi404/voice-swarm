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

# HELD-OUT v1: written Dec 5 before any model saw them. Its results were then inspected while fixing
# the local parser, so it is no longer clean; kept for comparison.
HELDOUT = [
    ("assemble into a ring formation", [("formation", "circle")]),
    ("everyone make an arrowhead pointing at the window to the east", [("formation", "v")]),
    ("draw a star in the air", [("formation", "custom")]),
    ("pause for two seconds and then form a square", [("hold", None), ("formation", "square")]),
    ("make the whole group twice as wide", [("scale", None)]),
    ("circle around the middle of the room counterclockwise", [("orbit", None)]),
    ("drones 4 and 5 go land", [("land", None)]),
    ("fly into the hallway", [("clarify", None)]),
]

# HELD-OUT v2: written Dec 5 after round 2, before any run on them. Never tune on these.
HELDOUT_V2 = [
    ("form a big circle in the center of the room", [("formation", "circle")]),
    ("make a plus sign", [("formation", "custom")]),
    ("all drones go back to the middle", [("move", None)]),
    ("tighten up the formation a little", [("scale", None)]),
    ("drones 1 and 2 orbit the room slowly then land", [("orbit", None), ("land", None)]),
    ("fly to the roof of the building", [("clarify", None)]),
]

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


def score(parser, n=6, arena=None, cases=None, label="dev"):
    arena = arena or Arena()
    cases = CASES if cases is None else cases
    ok = rejected = 0
    lat = []
    rows = []
    for text, expected in cases:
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
    extra = (f", self-corrections {parser.retries}, shape-point requests {parser.point_requests}"
             if hasattr(parser, "retries") else "")
    print(f"\n== {parser.name} [{label}]: {ok}/{len(cases)} exact ({100 * ok / len(cases):.0f}%), "
          f"{rejected} rejected by validator, median latency {sorted(lat)[len(lat) // 2] * 1000:.0f} ms{extra}")
    for hit, text, got in rows:
        print(f"  {'OK ' if hit else 'XX '} {text:60s} -> {got}")
    return ok / len(cases)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="also score Claude (needs ANTHROPIC_API_KEY)")
    ap.add_argument("--local", action="store_true", help="also score a local Ollama model (no API key)")
    ap.add_argument("--model", default=None, help="Ollama model for --local, e.g. qwen2.5:7b")
    a = ap.parse_args()
    parsers = [RuleParser()]
    if a.llm:
        parsers.append(LLMParser())
    if a.local:
        parsers.append(LocalParser(model=a.model))
    for p in parsers:
        score(p, label="dev")
        for cases, label in ((HELDOUT, "held-out v1 (seen)"), (HELDOUT_V2, "held-out v2 (clean)")):
            if hasattr(p, "retries"):
                p.retries = p.point_requests = 0
            score(p, cases=cases, label=label)
