# voice-swarm

**Speak a command and a drone swarm forms it.** Voice → LLM → safe formation control for Crazyflie quadrotors. It runs today in a PyBullet physics simulator and is built to move to a motion-capture lab with an Apple Vision Pro as the operator interface.

> "form a circle" · "create a V formation" · "fly in a circle around the room" · "drones 0 to 2 form a triangle then rotate 45 degrees"

Prototype for a project with Prof. Shreyas Sundaram (Purdue ECE): controlling a Crazyflie swarm with voice commands and LLMs.

---

## Why it's built this way

The LLM decides **what** the swarm should do. Deterministic, tested code decides **how** the drones move.

The LLM never outputs trajectories or motor commands. It fills in a small JSON plan built from 9 whitelisted actions (`formation`, `orbit`, `move`, `rotate`, `scale`, `hold`, `land`, `takeoff`, `clarify`). A validator rejects or clamps the plan before anything reaches the drones. The planner then handles assignment, spacing, speed limits and collision avoidance. This is the same split SwarmGPT (Schoellig lab, RA-L 2025) uses to fly Crazyflies safely.

```mermaid
flowchart LR
    A["Speech → text<br/>Whisper / Vision Pro"] -->|text| B["LLM parser<br/>Claude tool call<br/>(rules fallback)"]
    B -->|raw JSON plan| C["Validator<br/>whitelist · reject · clamp"]
    C -->|safe Plan| D["Planner<br/>Hungarian assignment<br/>synchronized motion · orbit<br/>collision guard"]
    D -->|velocities @ 48–50 Hz| E["Backend<br/>PyBullet · kinematic<br/>Crazyswarm2 (lab)"]
    E -.->|live positions| B
```

- **Parsing runs on its own thread**, so the control loop never waits on the LLM (~1 s).
- **A new command always preempts** the current one: the operator wins.
- **If the LLM or network fails**, the rule parser takes over automatically.
- **Commands can arrive over HTTP** (`POST /command`), which is the contract the Vision Pro app will use.

## Quick start (Windows)

```powershell
# Anaconda Prompt
conda create -n drones python=3.12 -y
conda activate drones
conda install -c conda-forge pybullet -y                 # prebuilt, no C++ compiler needed

git clone https://github.com/learnsyslab/gym-pybullet-drones.git
cd gym-pybullet-drones
pip install -e . --no-deps                               # skip torch / stable-baselines3 (not used)
pip install gymnasium transforms3d scipy pillow matplotlib
python gym_pybullet_drones\examples\pid.py               # drones flying = simulator OK

cd ..\voice-swarm
pip install -r requirements.txt
python -m pytest -q                                      # 32 tests (safety + SLAM)
python scripts\voice_demo.py --script --parser rules     # scripted demo in PyBullet
```

Linux works the same way: use `/` paths, and `sudo apt install build-essential portaudio19-dev` if pybullet has to compile.

## Usage

| Command | What it does |
|---|---|
| `python scripts\voice_demo.py --script` | Scripted 7-command demo in the PyBullet GUI |
| `python scripts\voice_demo.py` | Type commands in the terminal |
| `python scripts\voice_demo.py --voice` | Press Enter and speak for 4 s (Whisper, runs locally) |
| `python scripts\voice_demo.py --parser llm` | Use Claude (set `ANTHROPIC_API_KEY`) |
| `python scripts\voice_demo.py --serve 8765` | Accept commands over HTTP from a Vision Pro or another device |
| `python voice\voice_client.py --server http://<ip>:8765` | Vision Pro stand-in: mic → text → HTTP |
| `python scripts\acceptance_test.py --backend pybullet --runs 10` | Stress test: 20 commands × N random starts |
| `python eval\evaluate.py --llm` | Parser accuracy: rule baseline vs LLM on 23 commands |
| `python -m pytest -q -rs tests\test_slam_vo.py` | SLAM visual odometry tests (needs `opencv-python`, no dataset) |
| `python scripts\slam_vo_eval.py <TUM folder> --tum-fr1 --plot vo.png` | Score the VO on a TUM RGB-D sequence (ATE, RPE, plot) |

Without `ANTHROPIC_API_KEY` everything runs offline with the rule parser. For a free local LLM: install [Ollama](https://ollama.com/download), run `ollama pull qwen2.5:7b`, then use `--parser local`. To pick a different Claude model, set `SWARM_LLM_MODEL`.

### HTTP API

```
POST /command   {"text": "form a circle"}   -> {"queued": true}
GET  /state                                 -> {"positions": [[x, y], ...], "current_behavior": "..."}
```

## Results

| Check | Result |
|---|---|
| Test suite (safety + SLAM) | 32/32 pass (Dec 5, Windows) |
| Acceptance test, kinematic sim, rule parser | 50 runs × 20 commands: all pass. Worst closest approach 0.428 m; median time to formation 2.7 s |
| Scripted demo, PyBullet physics, 6 Crazyflies | 7/7 commands; 0 collisions; 0 drones left the room; closest approach 0.382 m (Dec 5 rerun: 0.446 m) |
| **Acceptance test, PyBullet physics, 6 Crazyflies** | **10 runs × 20 commands: all pass. 0 collisions, 0 drones left the room. Worst closest approach 0.454 m; median time to formation 2.5 s** |
| Parser accuracy, rule baseline | dev 18/23 · held-out v1 5/8 · **held-out v2 (clean) 4/6** · ~0 ms |
| Parser accuracy, local LLM (qwen2.5:7b via Ollama, no API key) | dev 16/23 · held-out v1 7/8 · **held-out v2 (clean) 5/6** · ~1.7–1.9 s median on a laptop CPU · invalid plans caught by the validator, none reached the drones |
| Parser accuracy, Claude | not run (needs an API key); `python eval\\evaluate.py --llm` |

The collision threshold is 0.25 m; formations keep at least 0.45 m between drones.

### SLAM prototype (no-mocap mode, in progress)

`perception/slam/` is a keyframe-based RGB-D visual odometry front end written from scratch with OpenCV and NumPy: ORB features, Hamming matching, PnP RANSAC on depth, and ATE/RPE scoring. On a synthetic 6 DoF drone sequence it tracks 6.8 m with **0.037 m ATE** and no lost frames. It is odometry only (no loop closure yet). **Not tested yet:** feeding it from the PyBullet drone camera, and accuracy on real data (TUM fr1/desk). Details, install and commands: [`perception/README.md`](perception/README.md).

### Rules vs. local LLM

The rule parser wins on the dev commands it was written alongside; the LLM generalizes better to new phrasings (12/14 vs 9/14 across both held-out sets) and can draw shapes the rules cannot (heart, plus sign). The prompt was tuned on dev and once on held-out v1, so **held-out v2 is the clean number**. The local parser adds a validator-feedback retry and a two-stage request for custom-shape points.

Full history of every bug, with dates, root causes and fixes: [`docs/BUG_REPORT.md`](docs/BUG_REPORT.md).

### What the acceptance test caught

| Bug | Symptom | Fix |
|---|---|---|
| Repulsion zone wider than formation spacing | Line and triangle formations never settled | Repulsion only acts inside the formation spacing |
| Sub-groups placed on top of drones that weren't moving | 0.248 m, "drones 3 to 5 form a triangle" | Slide the shape until its slots **and paths** clear the other drones |
| PID integral windup (target set 0.3 s ahead of the drone) | 0.123 m, 61° tilt, 2.38 m/s on "form a V pointing left" | Track velocity, reset integrators per command, 0.8 s synchronized speed ramp → 0.500 m, 8.6°, 0.88 m/s |

`python scripts\diagnose.py --seed N` replays any seed and reports the closest pair, their altitude and tilt, and their top speed, plus a plot.

## How it works

| Piece | Method |
|---|---|
| Which drone goes where | Hungarian assignment on squared distance (`scipy.optimize.linear_sum_assignment`) |
| Collision-free transitions | CAPT-style synchronized motion: every drone's velocity is scaled by the same factor, so all drones arrive together along straight lines |
| Sub-group moves | The new formation slides until its slots **and paths** stay ≥ 0.45 m from the drones that aren't moving |
| Orbit | Moving setpoints on a circle with velocity feed-forward |
| Last-line safety | Pairwise repulsion inside 0.43 m, plus a 0.8 m/s speed cap and the room bounds |
| Physics | gym-pybullet-drones Crazyflie CF2X with DSL PID; the planner's velocity becomes a short-horizon position target at a fixed altitude |
| Shapes | circle, line, V, grid, square, triangle, and `custom` (any polyline the LLM draws, resampled to N drones) |

## Repository layout

```
swarm_core/   schema.py (actions, validator) · parsers.py (LLM + rules) · formations.py
              planner.py · runner.py (threads, metrics, fallback) · command_server.py (HTTP)
sims/         backends.py (interface, kinematic, Crazyswarm2 sketch) · pybullet_backend.py
voice/        whisper_listener.py · voice_client.py
perception/   slam/: RGB-D visual odometry for "no-mocap mode" (in progress)
scripts/      voice_demo.py · acceptance_test.py · kinematic_demo.py · app_2d.py
eval/         evaluate.py (parser accuracy)
tests/        test_safety.py · test_slam_vo.py
```

## Roadmap

- [x] Voice/text → validated plan → formation control (kinematic sim)
- [x] PyBullet physics backend with 6 Crazyflies
- [x] HTTP command API (Vision Pro contract)
- [x] PyBullet acceptance test: 10 runs × 20 commands, 0 collisions
- [x] Local LLM evaluation (rules vs qwen2.5:7b, clean held-out set)
- [x] Voice end-to-end on a laptop mic: Whisper (separate process) → local LLM → PyBullet, ~2–4 s per command
- [x] RGB-D visual odometry prototype, scored on synthetic data (0.037 m ATE)
- [ ] **No-mocap mode:** one drone localizes with visual SLAM from its simulated RGB-D camera; measure drift (ATE) against ground truth
- [ ] Control-barrier-function safety filter in place of the repulsion guard
- [ ] Crazyswarm2 simulation, then real Crazyflies with motion capture
- [ ] visionOS app: on-device speech, planned formation shown in AR before execution

## Moving to the lab

| Today (sim) | In the lab |
|---|---|
| Whisper on a laptop | Apple Vision Pro on-device speech recognition → `POST /command` |
| PyBullet positions | Motion capture through Crazyswarm2 `motion_capture_tracking` |
| `PyBulletBackend` | `CrazyswarmBackend`: `takeoff`, `cmdPosition` streaming, `land` (`crazyflie_py`). Not yet tested on hardware |

## References

- Schuck et al., *SwarmGPT: Combining Large Language Models with Safe Motion Planning for Drone Swarm Choreography*, RA-L 2025. [arXiv:2412.08428](https://arxiv.org/abs/2412.08428)
- Lykov et al., *FlockGPT*, 2024. [arXiv:2405.05872](https://arxiv.org/abs/2405.05872)
- Turpin, Michael & Kumar, *CAPT: Concurrent Assignment and Planning of Trajectories for Multiple Robots*, IJRR 2014
- LeBlanc, Zhang, Koutsoukos & Sundaram, *Resilient Asymptotic Consensus in Robust Networks*, IEEE JSAC 2013
- Preiss et al., *Crazyswarm: A Large Nano-Quadcopter Swarm*, ICRA 2017 · [Crazyswarm2](https://imrclab.github.io/crazyswarm2)
- Panerati et al., *gym-pybullet-drones* · [repository](https://github.com/learnsyslab/gym-pybullet-drones)

## Author

Abhishek Tyagi, M.S. Interdisciplinary Engineering (Robotics), Purdue University · tyagi55@purdue.edu
