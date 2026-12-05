"""Run the Python RGB-D VO on a TUM-format sequence and score it against ground truth.

    python scripts/slam_vo_eval.py data/synth_drone --plot out.png
    python scripts/slam_vo_eval.py rgbd_dataset_freiburg1_desk --tum-fr1

Synthetic sequences: any TUM-format folder with groundtruth.txt, e.g. from a
synthetic RGB-D renderer.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from perception.slam import RgbdVO, TumSequence, ate, read_tum, rpe, write_tum  # noqa: E402
from perception.slam.rgbd_io import TUM_FR1  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--out", default=None, help="estimated trajectory (TUM format)")
    ap.add_argument("--plot", default=None)
    ap.add_argument("--tum-fr1", action="store_true", help="real TUM fr1 data (synthetic uses the same K)")
    a = ap.parse_args()

    seq = TumSequence(a.folder)
    gt_path = os.path.join(a.folder, "groundtruth.txt")
    t_gt, T_gt = read_tum(gt_path)
    # Start at the ground-truth pose of frame 0 so plots overlay without alignment
    T0 = T_gt[int(np.argmin(np.abs(t_gt - seq.rows[0][0])))]
    vo = RgbdVO(TUM_FR1, T_init=T0)

    ts, Ts, lost = [], [], 0
    t0 = time.perf_counter()
    for k, (t, rgb, depth) in enumerate(seq):
        if a.max_frames and k >= a.max_frames:
            break
        r = vo.track(rgb, depth)
        lost += (not r.ok)
        ts.append(t)
        Ts.append(r.T_wc)
    dt = time.perf_counter() - t0
    ts, Ts = np.array(ts), np.array(Ts)
    if a.out:
        write_tum(a.out, ts, Ts)

    res = ate(t_gt, T_gt, ts, Ts)
    path_len = np.linalg.norm(np.diff(res["gt_xyz"], axis=0), axis=1).sum()
    print(f"frames {len(ts)} | keyframes {len(vo.keyframes)} | coasted {lost} | {len(ts) / dt:.1f} fps")
    print(f"path {path_len:.2f} m | ATE RMSE {res['ate_rmse']:.3f} m (max {res['ate_max']:.3f}) | "
          f"rot RMSE {res['rot_rmse_deg']:.2f} deg | RPE/frame {rpe(t_gt, T_gt, ts, Ts) * 100:.2f} cm | "
          f"drift {res['ate_rmse'] / path_len * 100:.2f}% of path")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        g, e = res["gt_xyz"], res["est_xyz"]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        ax[0].plot(g[:, 0], g[:, 2], label="ground truth", color="#222")
        ax[0].plot(e[:, 0], e[:, 2], label="visual odometry", color="#d0582a", ls="--")
        ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("z (m)"); ax[0].axis("equal"); ax[0].legend()
        ax[0].set_title("Top view")
        ax[1].plot(res["t"] - res["t"][0], res["err"], color="#d0582a")
        ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("position error (m)")
        ax[1].set_title(f"ATE RMSE {res['ate_rmse']:.3f} m")
        fig.suptitle(os.path.basename(os.path.normpath(a.folder)))
        fig.tight_layout()
        fig.savefig(a.plot, dpi=120)
        print("plot ->", a.plot)


if __name__ == "__main__":
    main()
