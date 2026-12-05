"""Command schema shared by the LLM parser, the offline parser and the planner.

The LLM never outputs trajectories or motor commands. It outputs a short *plan*:
an ordered list of actions drawn from a small, whitelisted vocabulary. Everything
physical (assignment, spacing, speed limits, collision avoidance, arena bounds)
is handled deterministically by the planner. This mirrors the "LLM designs,
safety layer certifies" split used in SwarmGPT and similar systems.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

SHAPES = ["circle", "line", "v", "grid", "square", "triangle", "custom"]
ACTION_TYPES = ["formation", "orbit", "move", "rotate", "scale", "hold", "land", "takeoff", "clarify"]

# JSON Schema handed to the LLM as a tool definition (forced tool call).
PLAN_TOOL = {
    "name": "swarm_plan",
    "description": (
        "Translate the operator's spoken command into an ordered list of swarm actions. "
        "Actions run in sequence; each starts when the previous one finishes. "
        "Use 'clarify' (and nothing else) if the command is ambiguous or unsafe."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "actions": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": ACTION_TYPES},
                        "drones": {
                            "description": "'all' or a list of drone ids (0-indexed) this action applies to.",
                            "anyOf": [
                                {"type": "string", "enum": ["all"]},
                                {"type": "array", "items": {"type": "integer"}},
                            ],
                        },
                        "shape": {"type": "string", "enum": SHAPES,
                                  "description": "formation only"},
                        "center": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                                   "description": "metres, room frame. Omit to keep current centroid."},
                        "size": {"type": "number", "description": "formation radius / half-width in metres"},
                        "heading_deg": {"type": "number",
                                        "description": "direction the formation points (V tip, line normal); 0 = +x, 90 = +y"},
                        "points": {"type": "array",
                                   "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                                   "description": "custom shape only: points in normalised [-1,1] coordinates"},
                        "radius": {"type": "number", "description": "orbit radius in metres"},
                        "direction": {"type": "string", "enum": ["cw", "ccw"]},
                        "speed": {"type": "number", "description": "orbit tangential speed m/s"},
                        "duration_s": {"type": "number",
                                       "description": "orbit/hold duration; omit for 'until next command'"},
                        "keep_formation": {"type": "boolean",
                                           "description": "orbit: true = rigidly rotate current formation about center; "
                                                          "false = spread drones evenly on the orbit circle"},
                        "dx": {"type": "number"}, "dy": {"type": "number"},
                        "to": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "angle_deg": {"type": "number", "description": "rotate: positive = counter-clockwise"},
                        "factor": {"type": "number", "description": "scale: >1 expands"},
                        "question": {"type": "string", "description": "clarify only"},
                    },
                    "required": ["type"],
                },
            },
            "spoken_reply": {"type": "string", "description": "Short confirmation to read back to the operator."},
        },
        "required": ["actions", "spoken_reply"],
    },
}


@dataclass
class Arena:
    xmin: float = -3.0
    xmax: float = 3.0
    ymin: float = -3.0
    ymax: float = 3.0
    margin: float = 0.3       # keep drones this far from walls
    min_sep: float = 0.45     # minimum inter-drone spacing in a formation (m)
    vmax: float = 0.8         # m/s
    orbit_vmax: float = 0.6   # m/s

    @property
    def center(self):
        return ((self.xmin + self.xmax) / 2, (self.ymin + self.ymax) / 2)

    @property
    def max_radius(self):
        return min(self.xmax - self.xmin, self.ymax - self.ymin) / 2 - self.margin


class PlanError(ValueError):
    pass


@dataclass
class Plan:
    actions: list[dict[str, Any]]
    spoken_reply: str = ""
    source: str = ""          # "llm" | "rules"
    warnings: list[str] = field(default_factory=list)


def _num(x, name):
    if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x):
        raise PlanError(f"{name} must be a finite number, got {x!r}")
    return float(x)


def validate_plan(raw: dict, n_drones: int, arena: Arena) -> Plan:
    """Check an LLM/rule plan against the whitelist and clamp it to the arena.

    Hard errors (unknown action, bad ids) raise PlanError so nothing reaches the
    drones. Soft problems (too big, too fast) are clamped and reported as warnings.
    """
    if not isinstance(raw, dict) or not isinstance(raw.get("actions"), list) or not raw["actions"]:
        raise PlanError("plan must contain a non-empty 'actions' list")
    warnings: list[str] = []
    out = []
    for i, a in enumerate(raw["actions"]):
        if not isinstance(a, dict) or a.get("type") not in ACTION_TYPES:
            raise PlanError(f"action {i}: unknown type {a.get('type') if isinstance(a, dict) else a!r}")
        a = dict(a)
        t = a["type"]
        d = a.get("drones", "all")
        if d != "all":
            if not isinstance(d, list) or not d or not all(isinstance(k, int) and 0 <= k < n_drones for k in d):
                raise PlanError(f"action {i}: drone ids must be within 0..{n_drones - 1}, got {d!r}")
            d = sorted(set(d))
        a["drones"] = d
        if "center" in a:
            cx, cy = (_num(v, "center") for v in a["center"])
            ncx = min(max(cx, arena.xmin + arena.margin), arena.xmax - arena.margin)
            ncy = min(max(cy, arena.ymin + arena.margin), arena.ymax - arena.margin)
            if (ncx, ncy) != (cx, cy):
                warnings.append(f"center {cx:.2f},{cy:.2f} clamped to arena")
            a["center"] = [ncx, ncy]
        if t == "formation":
            if a.get("shape") not in SHAPES:
                raise PlanError(f"action {i}: formation needs a shape from {SHAPES}")
            if a["shape"] == "custom":
                pts = a.get("points")
                if not isinstance(pts, list) or len(pts) < 1:
                    raise PlanError(f"action {i}: custom shape needs 'points'")
                a["points"] = [[max(-1.0, min(1.0, _num(p[0], "x"))), max(-1.0, min(1.0, _num(p[1], "y")))]
                               for p in pts]
            if "size" in a:
                s = _num(a["size"], "size")
                if s <= 0:
                    raise PlanError(f"action {i}: size must be positive")
                a["size"] = s
        elif t == "orbit":
            if "radius" in a:
                r = _num(a["radius"], "radius")
                if r > arena.max_radius:
                    warnings.append(f"orbit radius {r:.2f} m reduced to {arena.max_radius:.2f} m (room size)")
                    r = arena.max_radius
                a["radius"] = max(r, 0.3)
            sp = _num(a.get("speed", 0.4), "speed")
            if sp > arena.orbit_vmax:
                warnings.append(f"orbit speed {sp:.2f} m/s capped at {arena.orbit_vmax}")
                sp = arena.orbit_vmax
            a["speed"] = max(sp, 0.05)
            if a.get("direction") not in ("cw", "ccw"):
                a["direction"] = "ccw"
        elif t == "move":
            if "to" not in a and "dx" not in a and "dy" not in a:
                raise PlanError(f"action {i}: move needs 'to' or 'dx'/'dy'")
        elif t == "rotate":
            a["angle_deg"] = _num(a.get("angle_deg", 90), "angle_deg")
        elif t == "scale":
            f = _num(a.get("factor", 1.5), "factor")
            if not 0.2 <= f <= 5:
                raise PlanError(f"action {i}: scale factor {f} out of range [0.2, 5]")
            a["factor"] = f
        elif t == "clarify":
            if len(raw["actions"]) != 1:
                raise PlanError("'clarify' must be the only action")
        for k in ("duration_s",):
            if k in a and a[k] is not None:
                a[k] = max(0.0, _num(a[k], k))
        out.append(a)
    # An open-ended orbit/hold never finishes, so anything queued after it would never run
    # ("orbit the room, then land"). Give it a default: one full lap, or 2 s of hold.
    import math as _m
    for k, a in enumerate(out[:-1]):
        if a["type"] in ("orbit", "hold") and a.get("duration_s") is None:
            if a["type"] == "orbit":
                r = a.get("radius", arena.max_radius * 0.8)
                a["duration_s"] = round(2 * _m.pi * r / a["speed"], 1)
                warnings.append(f"orbit before other actions had no duration; set to one lap ({a['duration_s']} s)")
            elif k > 0 or len(out) > 1:
                a["duration_s"] = 2.0
                warnings.append("hold before other actions had no duration; set to 2 s")
    # Canonicalise: a trailing 'hold' with no duration after other actions is a no-op (the drones already
    # hover at their last targets), so drop it. Flight behaviour is identical; it is logged, not hidden.
    while len(out) > 1 and out[-1]["type"] == "hold" and out[-1].get("duration_s") is None:
        out.pop()
        warnings.append("dropped trailing hold without duration (no-op)")
    return Plan(actions=out, spoken_reply=str(raw.get("spoken_reply", "")), warnings=warnings)
