# perception/ - "no-mocap mode" (stretch goal)

Goal: one drone stops using ground-truth position and instead localizes with RGB-D visual odometry from its own camera, while the formation still holds. Show its drift against ground truth.

## What is here

`perception/slam/` is a keyframe-based RGB-D visual odometry front end written from scratch in Python with OpenCV and NumPy (about 400 lines). It follows the standard feature-based pipeline used by systems such as ORB-SLAM2: ORB features, Hamming matching, PnP RANSAC on depth, pose chaining.

| File | Role |
|---|---|
| `rgbd_io.py` | TUM-format loader, camera intrinsics, trajectory I/O |
| `vo.py` | Keyframe-based RGB-D visual odometry |
| `metrics.py` | ATE (Umeyama alignment) and RPE, same as `evo_ape -a` |
| `pybullet_source.py` | Feeds the VO from `camera_rgbd()` and returns the drone's world position (**untested**) |

Design choices: keyframes only when tracking weakens (bounded memory), binary ORB descriptors with Hamming matching and a ratio test, tracking against the keyframe rather than the previous frame (less drift), and a constant-velocity guess that carries the pose through a lost frame.

## Results (synthetic RGB-D room, 300 frames, exact ground truth)

| Sequence | Path | ATE RMSE | Rotation RMSE | Lost frames | Keyframes |
|---|---|---|---|---|---|
| Synthetic drone, 6 DoF | 6.8 m | **0.037 m** | 1.5° | 0 | 27 of 300 |
| Synthetic planar | 6.0 m | **0.022 m** | 1.2° | 0 | 23 of 300 |

About 50 frames per second on one CPU core. This is odometry only: no loop closure or bundle adjustment yet, so drift still grows on long flights.

![VO vs ground truth](../docs/img/slam_vo_synth_drone.png)

The synthetic sequences are generated inside the tests; no dataset files are stored in the repo.

## Install and run

```powershell
# Anaconda Prompt, from the voice-swarm folder
conda activate drones
pip install "opencv-python>=4.8"                       # also listed in requirements.txt

python -m pytest -q -rs tests\test_slam_vo.py          # no dataset needed; must say "passed", not "skipped"
```

The SLAM tests skip (instead of failing) when OpenCV is missing, so check that they report `passed`.

To score the VO on real camera data, download a TUM RGB-D sequence such as [fr1/desk](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) (the `.tgz`, unpacked), then:

```powershell
python scripts\slam_vo_eval.py rgbd_dataset_freiburg1_desk --tum-fr1 --plot vo.png --out est.txt
```

It prints ATE and RPE against the dataset's ground truth, writes the estimated trajectory in TUM format (`--out`), and saves a top-down plot (`--plot`). `--max-frames N` limits the run for a quick check. Any folder in TUM format works.

## Status

| Check | Result |
|---|---|
| `tests/test_slam_vo.py` (Windows, Dec 5) | 2/2 pass |
| Full test suite with the SLAM code added | 32/32 pass |
| Scripted PyBullet demo after adding the SLAM code | 0 collisions, closest approach 0.446 m |
| Synthetic sequences | ATE 0.037 m (6 DoF) and 0.022 m (planar), table above |
| **Not tested yet** | `pybullet_source.py` (VO fed from the PyBullet drone camera), and ATE on any real dataset (TUM fr1/desk) |

## Next steps

1. Run `PyBulletVO` with drone 0 on Windows; add textured walls/boxes to the PyBullet world so ORB has features.
2. In `SwarmRunner`, use the VO position for drone 0 instead of `backend.get_positions()[0]`; log ATE during a formation sequence.
3. Real data: TUM fr1/desk (ORB-SLAM2 reports about 0.016 m there with its full back end).
4. Later: local bundle adjustment on the keyframes, then loop closure.

Only SLAM source I authored and have the right to publish goes in this repo.
