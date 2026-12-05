"""Python RGB-D visual odometry for the "no-mocap mode".

Written from scratch in Python with OpenCV and NumPy. It follows the standard
feature-based RGB-D pipeline (ORB features -> Hamming matching -> PnP RANSAC
on depth -> pose chain, as in ORB-SLAM2), with:

* keyframes created only when tracking against the current keyframe weakens
  (fewer inliers, large motion), so memory stays bounded;
* binary ORB descriptors matched with Hamming distance plus a ratio test;
* a constant-velocity guess that keeps the pose going through a lost frame,
  after which tracking re-anchors on a new keyframe.
"""
from .rgbd_io import Intrinsics, TumSequence, intrinsics_from_vfov, read_tum, write_tum
from .vo import RgbdVO, VOConfig
from .metrics import ate, rpe

__all__ = ["Intrinsics", "TumSequence", "intrinsics_from_vfov", "read_tum", "write_tum",
           "RgbdVO", "VOConfig", "ate", "rpe"]
