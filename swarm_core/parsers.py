"""Command parsers: text -> raw plan dict (validated later by schema.validate_plan).

LLMParser   : Claude with a forced tool call (structured output). Needs ANTHROPIC_API_KEY.
LocalParser : open-source LLM on this machine via Ollama, constrained to the same JSON schema.
              Free, offline, no API key (install Ollama, then `ollama pull qwen2.5:7b`).
RuleParser  : keyword fallback so the demo runs offline and as a baseline for evaluation.
"""
from __future__ import annotations

import json
import os
import re

from swarm_core.schema import PLAN_TOOL, Arena

SYSTEM_PROMPT = """You are the command interpreter for an indoor swarm of {n} Crazyflie nano-drones
flying in a motion-capture room. You translate the operator's spoken command into a plan using the
swarm_plan tool. You never output trajectories or motor commands; a separate planner handles
assignment, spacing, speed limits and collision avoidance.

Room frame (metres): x in [{xmin}, {xmax}], y in [{ymin}, {ymax}], centre {center}. +x is "forward"/"front
of the room", +y is "left". Drone ids are 0..{nm1}.

Current state:
{state}

Rules:
- Use the smallest number of actions that does what was asked. Sequence words ("then", "after that")
  become multiple actions in order.
- "around the room" means an orbit centred on the room centre with a large radius.
  "around <point>" means an orbit centred on that point.
- Relative words: "a bit" = 0.5 m, "a lot" = 1.5 m; "bigger/spread out/expand" = a 'scale' action with
  factor 1.5, "tighter/closer/huddle" = 'scale' with factor 0.67. These never create a new formation.
- Shape words: ring = circle; row/single file = line; chevron/arrowhead/flock of birds/geese = v;
  box = square. heading_deg is the direction the shape points: east/forward/+x = 0, north/left/+y = 90,
  west/back = 180, south/right = -90.
- Shapes you can't express with circle/line/v/grid/square/triangle (letters, stars, hearts, arrows):
  use shape "custom" and you MUST include "points": an ordered polyline of 8-20 [x, y] pairs in [-1, 1]
  that traces the shape. A custom formation without points is invalid.
- "wait/pause N seconds" = a 'hold' action with duration_s N. Never add 'hold' (or any action) the
  operator did not ask for: "form a circle" is exactly one formation action.
- If the command is ambiguous in a way that matters for safety or intent, or asks for something
  outside the vocabulary (e.g. "go outside", "fly at the person"), return a single 'clarify' action.
- spoken_reply: one short sentence that will be read back to the operator.
"""


class LLMParser:
    name = "llm"

    def __init__(self, model=None, arena: Arena | None = None):
        import anthropic  # imported lazily so the offline demo has no dependency
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("SWARM_LLM_MODEL", "claude-sonnet-5-5")
        self.arena = arena or Arena()

    def parse(self, text: str, n: int, state: dict) -> dict:
        a = self.arena
        sys = SYSTEM_PROMPT.format(n=n, nm1=n - 1, xmin=a.xmin, xmax=a.xmax, ymin=a.ymin, ymax=a.ymax,
                                   center=list(a.center), state=json.dumps(state))
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=sys,
            tools=[PLAN_TOOL],
            tool_choice={"type": "tool", "name": PLAN_TOOL["name"]},
            messages=[{"role": "user", "content": text}],
        )
        for block in msg.content:
            if block.type == "tool_use":
                return block.input
        raise RuntimeError("model did not return a tool call")


_NUM = r"(-?\d+(?:\.\d+)?)"
_WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10, "zero": 0}


# Worked examples help small local models far more than they help Claude.
FEW_SHOT = [
    ("form a circle then land",
     {"actions": [{"type": "formation", "shape": "circle", "drones": "all"}, {"type": "land", "drones": "all"}],
      "spoken_reply": "Forming a circle, then landing."}),
    ("drones 0 and 1 fly a slow lap around the room, clockwise",
     {"actions": [{"type": "orbit", "drones": [0, 1], "center": [0, 0], "direction": "cw", "speed": 0.25}],
      "spoken_reply": "Drones 0 and 1 orbiting the room clockwise."}),
    ("make the letter L",
     {"actions": [{"type": "formation", "shape": "custom", "drones": "all",
                   "points": [[-0.6, 1], [-0.6, 0.6], [-0.6, 0.2], [-0.6, -0.2], [-0.6, -0.6], [-0.6, -1],
                              [-0.2, -1], [0.2, -1], [0.6, -1]]}],
      "spoken_reply": "Making the letter L."}),
    ("hover in place for 4 seconds, then take off again",
     {"actions": [{"type": "hold", "drones": "all", "duration_s": 4}, {"type": "takeoff", "drones": "all"}],
      "spoken_reply": "Holding for 4 seconds, then taking off."}),
    ("fly out the window",
     {"actions": [{"type": "clarify", "question": "I can only fly inside the room. Where in the room should they go?"}],
      "spoken_reply": "I can only fly inside the room."}),
]


class LocalParser:
    """Open-source LLM served by Ollama on localhost; output constrained to PLAN_TOOL's JSON schema."""
    name = "local"

    def __init__(self, model=None, arena: Arena | None = None, host=None, timeout=120):
        self.model = model or os.environ.get("SWARM_LOCAL_MODEL", "qwen2.5:7b")
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.arena = arena or Arena()
        self.timeout = timeout
        self.retries = 0         # how often self-correction was needed (reported by eval)
        self.point_requests = 0  # how often the two-stage shape request was needed

    def _post(self, path, body):
        import urllib.request
        req = urllib.request.Request(self.host + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def parse(self, text: str, n: int, state: dict) -> dict:
        a = self.arena
        sys = SYSTEM_PROMPT.format(n=n, nm1=n - 1, xmin=a.xmin, xmax=a.xmax, ymin=a.ymin, ymax=a.ymax,
                                   center=list(a.center), state=json.dumps(state))
        sys += "\nReply with ONLY a JSON object with keys 'actions' and 'spoken_reply', matching the schema."
        msgs = [{"role": "system", "content": sys}]
        for q, ans in FEW_SHOT:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": json.dumps(ans)}]
        msgs.append({"role": "user", "content": text})
        raw = self._chat(msgs)
        self._fill_custom_points(raw, text)
        # Self-correction: if the validator rejects the plan, show the model the error once.
        from swarm_core.schema import PlanError, validate_plan
        try:
            validate_plan(raw, n, a)
        except PlanError as e:
            self.retries += 1
            msgs += [{"role": "assistant", "content": json.dumps(raw)},
                     {"role": "user", "content": f"That plan was rejected by the validator: {e}. "
                                                  f"Return a corrected plan for the same command."}]
            raw = self._chat(msgs)
            self._fill_custom_points(raw, text)
        return raw

    POINTS_SCHEMA = {"type": "object", "required": ["points"], "properties": {"points": {
        "type": "array", "minItems": 8, "maxItems": 20,
        "items": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}}}}}

    def _fill_custom_points(self, raw, text):
        """Two-stage shapes: a custom formation without points gets a second, points-only request."""
        for act in raw.get("actions", []) if isinstance(raw, dict) else []:
            if isinstance(act, dict) and act.get("shape") == "custom" and not act.get("points"):
                self.point_requests += 1
                out = self._post("/api/chat", {"model": self.model, "stream": False,
                                               "format": self.POINTS_SCHEMA, "options": {"temperature": 0},
                                               "messages": [
                    {"role": "system", "content": "You trace shapes for a drone formation. Return 8-20 [x, y] "
                                                  "points in [-1, 1] (x right, y up), in drawing order, evenly "
                                                  "spaced along the outline of the shape."},
                    {"role": "user", "content": "the letter L"},
                    {"role": "assistant", "content": json.dumps({"points": [[-0.6, 1], [-0.6, 0.6], [-0.6, 0.2],
                        [-0.6, -0.2], [-0.6, -0.6], [-0.6, -1], [-0.2, -1], [0.2, -1], [0.6, -1]]})},
                    {"role": "user", "content": f"The shape described in this command: {text}"}]})
                act["points"] = json.loads(out["message"]["content"])["points"]

    def _chat(self, msgs):
        out = self._post("/api/chat", {"model": self.model, "messages": msgs, "stream": False,
                                       "format": PLAN_TOOL["input_schema"], "options": {"temperature": 0}})
        return json.loads(out["message"]["content"])


class RuleParser:
    """Deliberately simple. It exists to (1) run with no API key, (2) be the baseline the LLM must beat."""
    name = "rules"

    def __init__(self, arena: Arena | None = None):
        self.arena = arena or Arena()

    def _drones(self, s, n):
        s2 = s
        for w, k in _WORDNUM.items():
            s2 = re.sub(rf"\b{w}\b", str(k), s2)
        m = re.search(r"drones? (\d+)\s*(?:to|through|-)\s*(\d+)", s2)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            return [i for i in range(lo, hi + 1) if i < n]
        m = re.search(r"drones? ((?:\d+(?:\s*,\s*|\s+and\s+|\s+))*\d+)", s2)
        if m:
            return [int(x) for x in re.findall(r"\d+", m.group(1)) if int(x) < n]
        if "even" in s2:
            return list(range(0, n, 2))
        if "odd" in s2:
            return list(range(1, n, 2))
        return "all"

    def _one(self, s, n):
        d = self._drones(s, n)
        base = {"drones": d}
        ac = list(self.arena.center)
        if re.search(r"\b(land|come down|touch down)\b", s):
            return {"type": "land", **base}
        if re.search(r"\b(take ?off|lift off|get up)\b", s):
            return {"type": "takeoff", **base}
        if re.search(r"\b(stop|hold|freeze|stay|hover)\b", s):
            return {"type": "hold", **base}
        if re.search(r"(fly|go|move)?.*(circle|loop|lap)s? around|orbit|circle the room|around the room", s):
            direction = "cw" if re.search(r"clockwise", s) and "counter" not in s and "anti" not in s else "ccw"
            speed = 0.5 if "fast" in s else (0.25 if "slow" in s else 0.4)
            return {"type": "orbit", "center": ac, "direction": direction, "speed": speed,
                    "keep_formation": "keep" in s or "formation" in s, **base}
        shape = None
        for pat, sh in [(r"\bv\b|vee|v[- ]?formation|v[- ]?shape|chevron|arrowhead", "v"),
                        (r"circle|ring", "circle"), (r"\bline\b|row|single file", "line"),
                        (r"grid|matrix|block", "grid"), (r"square|box", "square"), (r"triangle", "triangle")]:
            if re.search(pat, s):
                shape = sh
                break
        if shape:
            a = {"type": "formation", "shape": shape, **base}
            m = re.search(rf"(?:radius|size|width)\s*(?:of)?\s*{_NUM}", s)
            if m:
                a["size"] = float(m.group(1))
            if shape == "v":
                if "left" in s:
                    a["heading_deg"] = 90
                elif "right" in s:
                    a["heading_deg"] = -90
                elif "back" in s:
                    a["heading_deg"] = 180
            if re.search(r"(in the )?(center|centre|middle)", s):
                a["center"] = ac
            return a
        if re.search(r"rotate|turn|spin", s):
            m = re.search(rf"{_NUM}\s*deg", s)
            ang = float(m.group(1)) if m else 90.0
            if re.search(r"\bclockwise", s) and "counter" not in s and "anti" not in s:
                ang = -ang
            return {"type": "rotate", "angle_deg": ang, **base}
        if re.search(r"bigger|expand|spread|wider|larger", s):
            return {"type": "scale", "factor": 1.5, **base}
        if re.search(r"smaller|tighter|closer|shrink|contract", s):
            return {"type": "scale", "factor": 0.67, **base}
        dirs = {"left": (0, 1), "right": (0, -1), "forward": (1, 0), "front": (1, 0), "back": (-1, 0),
                "up": (0, 1), "down": (0, -1), "north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0)}
        for w, (ux, uy) in dirs.items():
            if re.search(rf"\b{w}\b", s):
                m = re.search(rf"{_NUM}\s*(?:m\b|meter|metre)", s)
                dist = float(m.group(1)) if m else (1.5 if "a lot" in s else 0.5 if "bit" in s else 1.0)
                return {"type": "move", "dx": ux * dist, "dy": uy * dist, **base}
        if re.search(r"center|centre|middle", s):
            return {"type": "move", "to": ac, **base}
        return None

    def parse(self, text: str, n: int, state: dict | None = None) -> dict:
        s = text.lower().strip()
        parts = re.split(r",?\s*\b(?:and then|then|after that|followed by)\b\s*", s)
        actions = [a for a in (self._one(p, n) for p in parts if p) if a]
        if not actions:
            return {"actions": [{"type": "clarify", "question": f"I didn't understand '{text}'."}],
                    "spoken_reply": "Sorry, could you rephrase that?"}
        return {"actions": actions, "spoken_reply": "OK: " + ", then ".join(a["type"] for a in actions)}


def make_parser(prefer="auto", arena=None):
    if prefer == "local":
        return LocalParser(arena=arena)
    if prefer in ("auto", "llm") and os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return LLMParser(arena=arena)
        except ImportError:
            if prefer == "llm":
                raise
    if prefer == "llm":
        raise RuntimeError("ANTHROPIC_API_KEY not set")
    return RuleParser(arena=arena)
