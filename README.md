# voice-swarm

Speak a command ("form a circle", "create a V formation", "fly in a circle around the room") and a swarm of Crazyflie quadrotors carries it out: in a PyBullet physics simulator today, and on real Crazyflies with motion capture via Crazyswarm2 next.

```
speech ─▶ text ─▶ LLM (forced tool call) ─▶ JSON plan ─▶ validator ─▶ planner ─▶ backend
          Whisper   Claude │ rule fallback    9 actions   reject/clamp   assignment,   PyBullet │ kinematic
                                                                         spacing,      │ Crazyswarm2
                                                                         orbit, limits
```

The LLM decides **what** the swarm should do. Deterministic, tested code decides **how** the drones move. An invalid or unsafe plan never reaches the drones.

## Setup (Ubuntu 22.04 / 24.04)

```bash
sudo apt update && sudo apt install -y build-essential git ffmpeg portaudio19-dev
conda create -n drones python=3.12 -y && conda activate drones

# physics simulator (Crazyflie CF2X model + PID controller)
git clone https://github.com/learnsyslab/gym-pybullet-drones.git
cd gym-pybullet-drones && pip install -e . && cd ..       # compiles pybullet, a few minutes
python gym-pybullet-drones/gym_pybullet_drones/examples/pid.py   # drones flying = OK

# this repo
cd voice-swarm
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-...        # optional; without it the rule parser is used
```

## Run

```bash
python scripts/voice_demo.py --script               # scripted meeting demo in PyBullet
python scripts/voice_demo.py                        # type commands in the terminal
python scripts/voice_demo.py --voice                # press Enter, speak for 4 s
python scripts/voice_demo.py --backend kinematic    # no PyBullet needed

python -m pytest -q                                              # safety tests
python scripts/acceptance_test.py --backend kinematic --runs 30  # fast gate
python scripts/acceptance_test.py --backend pybullet --runs 10   # physics gate
python eval/evaluate.py --llm                                    # parser accuracy: rules vs LLM
```

## Layout

| path | what |
|---|---|
| `swarm_core/schema.py` | action vocabulary, LLM tool schema, `validate_plan` |
| `swarm_core/parsers.py` | `LLMParser` (Claude tool call) and `RuleParser` (offline baseline + fallback) |
| `swarm_core/formations.py` | circle, line, V, grid, square, triangle, custom polyline; spacing fit |
| `swarm_core/planner.py` | Hungarian assignment, synchronized (CAPT-style) motion, orbit, sub-group clearance, repulsion guard |
| `swarm_core/runner.py` | parser thread + control loop glue; safety metrics; LLM→rules fallback |
| `sims/backends.py` | `SwarmBackend` interface, kinematic sim, Crazyswarm2 sketch |
| `sims/pybullet_backend.py` | gym-pybullet-drones backend; `camera_rgbd()` for the SLAM stretch goal |
| `voice/whisper_listener.py` | push-to-talk speech-to-text (faster-whisper, local) |
| `scripts/` | `voice_demo.py`, `acceptance_test.py`, 2D `kinematic_demo.py` / `app_2d.py` |
| `eval/` | parser evaluation set + results |
| `perception/` | SLAM bridge (stretch goal, see `perception/README.md`) |

## Status (Nov 25)

| check | result |
|---|---|
| safety unit tests | 27/27 pass |
| acceptance test, kinematic, rule parser | 30 runs × 20 commands, all pass; worst min distance 0.348 m; median time to formation 2.3 s |
| acceptance test, PyBullet | to run on the dev PC (Nov 26) |
| parser eval, rules | 18/23 exact; misses letter shapes, "geese flying south", timed waits, even/odd groups |
| parser eval, Claude | to run with an API key (Nov 27) |
