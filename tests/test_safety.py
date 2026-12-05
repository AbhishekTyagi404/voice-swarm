"""Quick checks that bad plans never reach the drones and formations stay safe.  Run: python -m pytest -q"""
import numpy as np
import pytest

from swarm_core.formations import make_shape, fit_spacing, min_spacing
from swarm_core.planner import SwarmPlanner
from swarm_core.schema import Arena, PlanError, validate_plan

A = Arena()


@pytest.mark.parametrize("raw", [
    {"actions": []},
    {"actions": [{"type": "self_destruct"}]},
    {"actions": [{"type": "formation", "shape": "pentagram"}]},
    {"actions": [{"type": "formation", "shape": "circle", "drones": [0, 99]}]},
    {"actions": [{"type": "scale", "factor": 50}]},
    {"actions": [{"type": "formation", "shape": "circle", "size": float("nan")}]},
    {"actions": [{"type": "clarify", "question": "?"}, {"type": "land"}]},
])
def test_rejects_invalid(raw):
    with pytest.raises(PlanError):
        validate_plan(raw, 6, A)


def test_clamps_out_of_room():
    p = validate_plan({"actions": [{"type": "orbit", "radius": 20, "speed": 5, "center": [10, 10]}]}, 6, A)
    a = p.actions[0]
    assert a["radius"] <= A.max_radius and a["speed"] <= A.orbit_vmax
    assert A.xmin < a["center"][0] < A.xmax
    assert len(p.warnings) == 3


@pytest.mark.parametrize("shape", ["circle", "line", "v", "grid", "square", "triangle"])
@pytest.mark.parametrize("n", [3, 6, 10])
def test_spacing(shape, n):
    pts, _ = fit_spacing(shape, n, 0.2, 0, None, A.min_sep)
    assert min_spacing(pts) >= A.min_sep - 1e-9


def test_formation_converges_inside_room():
    rng = np.random.default_rng(0)
    pos = rng.uniform(-2, 2, (8, 2))
    pl = SwarmPlanner(8, A)
    pl.submit(validate_plan({"actions": [{"type": "formation", "shape": "v", "size": 5}]}, 8, A), pos)
    for _ in range(1500):
        pos = pos + pl.step(pos, 0.02) * 0.02
    assert np.abs(pos - pl.slots).max() < 0.05
    assert (pos > A.xmin).all() and (pos < A.xmax).all()


def test_orbit_then_land_gets_a_duration():
    """Without a duration the orbit never ends and the queued land would never run."""
    p = validate_plan({"actions": [{"type": "orbit", "speed": 0.4}, {"type": "land"}]}, 6, A)
    assert p.actions[0]["duration_s"] > 0 and p.actions[1]["type"] == "land"
    pl = SwarmPlanner(6, A)
    pos = np.c_[np.linspace(-1, 1, 6), np.zeros(6)]
    pl.submit(p, pos)
    for _ in range(int((p.actions[0]["duration_s"] + 5) / 0.02)):
        pos = pos + pl.step(pos, 0.02) * 0.02
    assert pl.landed.all()


def test_trailing_hold_without_duration_is_dropped():
    p = validate_plan({"actions": [{"type": "formation", "shape": "circle"}, {"type": "hold"}]}, 6, A)
    assert [a["type"] for a in p.actions] == ["formation"]
    assert any("no-op" in w for w in p.warnings)
    # a lone hold ("stop") is kept
    assert validate_plan({"actions": [{"type": "hold"}]}, 6, A).actions[0]["type"] == "hold"


def test_formation_after_land_takes_off():
    pl = SwarmPlanner(6, A)
    pos = np.c_[np.linspace(-1, 1, 6), np.zeros(6)]
    pl.submit(validate_plan({"actions": [{"type": "land"}]}, 6, A), pos)
    pl.step(pos, 0.02)
    assert pl.landed.all()
    pl.submit(validate_plan({"actions": [{"type": "formation", "shape": "circle"}]}, 6, A), pos)
    assert not pl.landed.any()
    for _ in range(1500):
        pos = pos + pl.step(pos, 0.02) * 0.02
    assert np.abs(pos - pl.slots).max() < 0.05
