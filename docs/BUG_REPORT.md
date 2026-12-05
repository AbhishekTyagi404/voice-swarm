# Bug Report: voice-swarm

All bugs and setup issues found since development started on **Nov 25, 2026**, in the order they were found.
Times are US Eastern (Indianapolis). "Found" times marked `~` come from the development session log; fix times are the commit times (`git log`).

**Severity:**
- **Critical**: drones could collide or fly unsafely.
- **High**: a command does the wrong thing.
- **Medium**: a feature breaks or the demo is blocked.
- **Low**: cosmetic, or a tooling issue.

## Summary

| ID | Found | Severity | Area | Bug | Status | Fix commit |
|---|---|---|---|---|---|---|
| B01 | Nov 25 ~22:30 | High | Planner | Repulsion zone wider than formation spacing; line/triangle never settle | Fixed | `d0a5122` |
| B02 | Nov 25 ~22:30 | High | Planner | Sub-group formation placed on top of drones that aren't moving; deadlock | Fixed | `d0a5122` |
| B03 | Nov 25 ~22:35 | Critical | Planner | Per-drone speed clipping breaks synchronized motion; drones pass within 0.27 m | Fixed | `d0a5122` |
| B04 | Nov 25 ~22:43 | Medium | App | Input thread crashes on EOF when running headless as an HTTP server | Fixed | `ddf15c3` |
| B05 | Nov 25 ~22:43 | Low | Planner | Divide-by-zero warning in speed cap for stationary drones | Fixed | `ddf15c3` |
| E01 | Nov 25 ~22:57 | Medium | Setup | pybullet won't install on Windows (needs MSVC compiler) | Worked around | (README) |
| B06 | Nov 25 ~23:58 | Low | Visuals | Stale target markers stay on screen during orbit | Fixed | `1077eae` |
| B07 | Nov 25 ~23:59 | Low | Visuals | Drone shadows look like extra "ghost" drones | Fixed | `1077eae` |
| B08 | Nov 26 ~00:00 | Low | Visuals | PyBullet "User debug draw failed" from too many trail lines | Fixed | `1077eae` |
| B09 | Nov 26 ~00:01 | Critical | Planner | Sub-group paths skim past drones that aren't moving: 0.248 m in physics | Fixed | `1077eae` |
| T01 | Nov 26 ~00:10 | Low | Repo | Commit stored Windows line endings; whole-file diffs | Fixed | `1077eae` |
| B10 | Nov 26 ~00:17 | Critical | Control | PID integral windup: 0.123 m approach, 61° tilt, 2.38 m/s | Fixed | `ae10bdb` |
| E02 | Dec 5 ~15:46 | Medium | Setup | Claude API returns 401 (placeholder key) | Worked around | `1de573c` (local LLM) |
| E03 | Dec 5 ~15:51 | Low | Setup | `ollama` not found on PATH after install | Resolved | (instructions) |
| T02 | Dec 5 ~15:47 | Low | Tooling | Git lock files left behind in the repo, blocking GitHub Desktop | Fixed | (cleanup) |
| B11 | Dec 5 ~15:59 | High | LLM | Local LLM adds unrequested `hold` actions | Mitigated | `92795ad`, `98e0ee1` |
| B12 | Dec 5 ~15:59 | High | LLM | Local LLM emits `custom` shapes with no points | Fixed | `98e0ee1` |
| B13 | Dec 5 ~15:59 | Medium | LLM | Local LLM misses synonyms (chevron, geese, spread out, wait N s) | Mostly fixed | `92795ad` |
| B14 | Dec 5 ~16:05 | High | Validator | "Orbit, then land" never lands (open-ended orbit blocks the queue) | Fixed | `98e0ee1` |
| E04 | Dec 5 ~16:09 | Medium | Voice | `_vcomp_barrier` entry point not found (OpenMP clash with PyBullet) | Fixed | `648582d` |
| E05 | Dec 5 ~16:11 | Medium | Voice | `OMP: Error #15` libiomp5md vs libomp (Intel vs LLVM OpenMP) | Fixed | `750114a` |
| B15 | Dec 5 ~16:13 | Medium | Voice | First command took 8 s; no clear cue for when to speak | Fixed | `b85989b` |
| E06 | Dec 5 ~16:17 | Medium | Voice | Whisper picks CUDA, fails on missing `cublas64_12.dll` | Fixed | `800c3d9` |
| B16 | Dec 5 ~16:20 | Medium | Voice | Misrecognition under CPU load ("form a circle" → "It has been for myself") | Mitigated | `4e5a991` |
| B17 | Dec 5 ~16:21 | High | Planner | Movement command after "land" leaves drones on the floor | Fixed | `bb551f3` |

**Totals:**
- 25 issues: 17 code bugs (B), 6 environment issues (E) and 2 tooling issues (T).
- 3 critical, all fixed and verified in physics.
- Found by: the acceptance tests 5 (3 kinematic, 2 in physics; B10 was then diagnosed with `scripts/diagnose.py`), the parser evaluation 3, writing new tests 1, and live runs or setup the rest.

## Details

### B01: Repulsion fights formations
- **Found:** Nov 25 ~22:30, during the first kinematic acceptance test.
- **Symptom:** "form a line" and "drones 3 to 5 form a triangle" never converged.
- **Root cause:** the collision-avoidance repulsion acted inside 2 × 0.25 = 0.5 m. That's wider than the formation's own drone spacing (0.44 m), so the repulsion pushed drones out of the slots the planner sent them to.
- **Fix:** repulsion acts only *inside* the formation spacing (safety radius = 0.4 × min_sep, later 0.48 × min_sep).
- **Verified:** acceptance test, 10 runs × 20 commands, all converge.

### B02: Sub-group lands on other drones
- **Found:** Nov 25 ~22:30, acceptance test.
- **Symptom:** "drones 3 to 5 form a triangle" deadlocked against drones 0–2.
- **Root cause:** the sub-group's shape was centered on its own centroid, which overlapped the slots of the drones that weren't moving.
- **Fix:** `_clear_of_others()` slides the shape until no slot is within min_sep of another drone.

### B03: Unsynchronized motion
- **Found:** Nov 25 ~22:35, acceptance test (worst approach 0.273 m).
- **Root cause:** each drone's speed was clipped on its own. Optimal (Hungarian) assignment only guarantees non-crossing paths if all drones move *in proportion*, as in CAPT.
- **Fix:** one shared scaling factor for every drone's tracking velocity. Minimum formation spacing raised from 0.35 m to 0.45 m.
- **Verified:** 30 runs × 20 commands, worst approach 0.348 m (kinematic).

### B04, B05: Headless server crash, divide warning
- **Found:** Nov 25 ~22:43, while testing the HTTP command API.
- **B04:** `input()` raised EOFError when started with no terminal (pure `--serve` mode). Fix: catch EOFError and keep serving.
- **B05:** `v / speed` evaluated for stationary drones (0/0). Fix: `v * min(1, vmax / max(speed, 1e-9))`.

### E01: pybullet install fails on Windows
- **Found:** Nov 25 ~22:57.
- **Symptom:** `error: Microsoft Visual C++ 14.0 or greater is required`.
- **Workaround:** `conda install -c conda-forge pybullet` (prebuilt), then `pip install -e . --no-deps` for gym-pybullet-drones, skipping torch and stable-baselines3, which aren't used.

### B06, B07, B08: Visualization issues
- **Found:** Nov 25 23:58 – Nov 26 00:00, during the first physics demo on Windows.
- **B06:** the orbit passed `slots=None`, so the previous formation's X markers stayed on screen. Fix: clear the markers while orbiting.
- **B07:** PyBullet shadows looked like offset ghost drones. Fix: `COV_ENABLE_SHADOWS = 0`.
- **B08:** too many trail segments (lifeTime 4 s, every 4 ticks) overflowed PyBullet's debug buffer. Fix: every 6 ticks, lifeTime 3 s.

### B09: Sub-group paths skim past drones that aren't moving
- **Found:** Nov 26 ~00:01, first PyBullet acceptance test, seed 0.
- **Symptom:** closest approach 0.248 m (threshold 0.25 m) during "drones 3 to 5 form a triangle". The kinematic sim showed 0.35 m; physics lag removed the margin.
- **Root cause:** the CAPT guarantee covers only drones that move *together*. The moving group's straight paths passed near drones 0–2, which held still.
- **Fix:** `_clearance()` checks both slots *and* straight-line paths (segment-to-point distance) against the drones that aren't moving. The repulsion zone was widened to 0.43 m with stronger gain.
- **Verified:** kinematic worst case 0.348 → 0.427 m (50 runs). PyBullet seed 0: 0.248 → 0.450 m.

### T01: Line endings
- **Found:** Nov 26 ~00:10.
- **Symptom:** two files committed with CRLF line endings showed as whole-file changes.
- **Fix:** normalized to LF, and added `.gitattributes` (`* text=auto eol=lf`).

### B10: PID integral windup (most serious bug)
- **Found:** Nov 26 ~00:17, PyBullet acceptance test (10 runs), seed 4.
- **Symptom:** "form a V pointing left" brought drones 0 and 2 within **0.123 m** for 22 control ticks.
- **Diagnosis (`scripts/diagnose.py`):** max tilt **61°** and max speed **2.38 m/s**, while the planner caps speed at 0.8 m/s. Drone 0 flew the wrong way. The same seed in the kinematic sim gave 0.493 m.
- **Root cause:**
  - The backend set each drone's target position 0.3 s *ahead* of it, so a moving drone always had ~0.24 m of position error.
  - DSL PID's position integral (I = 0.05, clip ±2 m·s) wound up to ~0.1 N, about 21° of built-in tilt.
  - A direction reversal on the 16th command released it.
- **Fix:**
  - lookahead of one control step, so the PID tracks velocity and the planner owns position
  - reset the integrators on every new command
  - a 0.8 s synchronized speed ramp
- **Verified:** seed 4: 0.500 m, 8.6° tilt, 0.88 m/s. **PyBullet acceptance: 10 runs × 20 commands, 0 collisions, worst 0.454 m.**

### E02, E03: LLM setup
- **E02** (Dec 5 ~15:46): `401 invalid x-api-key`. The placeholder text was used as the API key. Instead of buying an API key, we added a free local LLM (`LocalParser`, Ollama + qwen2.5:7b).
- **E03** (Dec 5 ~15:51): `'ollama' is not recognized`. A terminal opened before the install doesn't see the new PATH. Fix: open a new terminal.

### T02: Git lock files
- **Found:** Dec 5 ~15:47.
- **Symptom:** a commit from the dev shell couldn't delete `.git/HEAD.lock` and `.git/objects/maintenance.lock`, which would make later git and GitHub Desktop commands fail with "File exists".
- **Fix:** removed the two stale locks after delete permission was granted. Later commits leave no locks.

### B11, B12, B13: Local LLM output quality
- **Found:** Dec 5 ~15:59, first `evaluate.py --local` run (dev 13/23, 4 rejected).
- **B11:** unrequested trailing `hold` actions, likely taught by a worked example. Fixes:
  - removed that example
  - added a prompt rule
  - the validator drops a trailing hold *with no duration*, which doesn't change how the drones fly; it's logged as a warning

  Trailing holds *with* a duration still appear. They're harmless in flight, but scored as errors.
- **B12:** `custom` shapes without `points` (the schema didn't require them). Fixes: a validator-feedback retry, plus a two-stage request with a points-required schema.
- **B13:** synonyms missed ("chevron", "geese", "spread out", "wait five seconds"). Fix: a shape glossary and compass headings in the prompt; "spread out/tighter" = scale; "wait N s" = hold.
- **Validator:** every invalid plan was rejected before reaching the drones (0 unsafe plans executed).
- **Result:** dev 13 → 16/23. **Clean held-out set: local LLM 5/6 vs. rules 4/6.**

### B14: "Orbit, then land" never lands
- **Found:** Dec 5 ~16:05, while writing held-out test v2, before any run.
- **Root cause:** an orbit (or hold) with no duration runs "until the next command", so actions queued after it never start.
- **Fix:** the validator gives an open-ended orbit/hold followed by more actions a default duration: one full lap, or 2 s. It's logged as a warning.
- **Verified:** new unit test `test_orbit_then_land_gets_a_duration` (the drones actually land).

### E04, E05, E06: Voice pipeline on Windows
- **E04** (Dec 5 ~16:09): `entry point _vcomp_barrier could not be located in ctranslate2.dll`. PyBullet loaded an older `vcomp140.dll` first. First attempt: load Whisper before PyBullet, which led to E05.
- **E05** (Dec 5 ~16:11 / ~16:15): `OMP: Error #15: Initializing libomp.dll, but found libiomp5md.dll already initialized`.
  - The clash is *inside* the Whisper process: CTranslate2 uses Intel OpenMP, while conda-forge NumPy/OpenBLAS uses LLVM OpenMP.
  - Fix: speech runs in a child process (`voice/listen_worker.py`, JSON over stdin/stdout), using a separate conda env `voice` with pip NumPy.
  - The unsafe workaround `KMP_DUPLICATE_LIB_OK=TRUE` was deliberately *not* used.
- **E06** (Dec 5 ~16:17): `Library cublas64_12.dll is not found`. `device="auto"` picked CUDA because an NVIDIA driver exists. Fix: default to CPU (`SWARM_WHISPER_DEVICE` to override).

### B15: Slow first command, unclear speaking cue
- **Found:** Dec 5 ~16:13.
- **Symptom:** the first command took 8 s (the model loading into memory while PyBullet ran). The user spoke without starting a recording.
- **Fix:** warm up the local model in the background at startup (`[llm] local model loaded`); an explicit banner and `>>> SPEAK NOW <<<` cue.

### B16: Speech misrecognition
- **Found:** Dec 5 ~16:20.
- **Symptom:** "form a circle" was heard as "It has been for myself." / "I'll pour my shell into it." with PyBullet running. The standalone mic test was perfect.
- **Safety:** the LLM answered with `clarify` ("I can only fly inside the room"), and **the drones did not move**.
- **Mitigation:**
  - default model `base.en` → `small.en`
  - beam search 5
  - hotwords for the drone vocabulary
  - fuller initial prompt
  - optional 5 s recordings (`SWARM_VOICE_SECONDS`)

### B17: Formation after "land" leaves drones on the floor
- **Found:** Dec 5 ~16:21, live voice demo ("Land." → "Create a circle.").
- **Symptom:** the target markers moved into a circle, but the landed drones stayed on the ground.
- **Root cause:** the planner zeroes velocity for landed drones, and nothing ever took them off again.
- **Fix:** any formation/move/rotate/scale/orbit command takes off the landed drones it involves first.
- **Verified:** new unit test `test_formation_after_land_takes_off`; 30 tests and 30 kinematic acceptance runs pass.

## Open issues

| Issue | Impact | Next step |
|---|---|---|
| Local LLM still adds trailing `hold` with a duration | Harmless in flight; lowers the dev score | Leave it; quote held-out v2 instead of dev |
| Speech accuracy with `small.en` not yet measured live | Possible mishearings in the demo | Live test; fall back to typed commands if needed |
| Claude parser never run live (no API key) | Claude accuracy unknown | Run `evaluate.py --llm` if a key becomes available |
| `CrazyswarmBackend` untested on hardware | Lab deployment risk | Crazyswarm2 simulator first, then 2–3 real Crazyflies |
