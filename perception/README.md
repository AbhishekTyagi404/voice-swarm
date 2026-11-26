# perception/ - "no-mocap mode" (stretch goal, Nov 29-30)

Goal: one drone stops using ground-truth position and instead localizes with visual odometry / SLAM from its own simulated RGB-D camera. The formation should still hold. Show its drift against ground truth.

Plan
1. `sims/pybullet_backend.py::camera_rgbd(drone=0)` already returns 640x480 RGB + metric depth with a RealSense-like 69 deg FOV.
2. Add a few textured objects to the PyBullet world (walls, boxes) so features exist.
3. Stream frames to the SLAM tracker: simplest is a local socket/zeromq or a ROS 2 topic; the tracker gets a new input device (`InputDeviceInterface` implementation) for "pybullet".
4. The tracker returns a pose; `SwarmRunner` uses it for drone 0 instead of `backend.get_positions()[0]`.
5. Log ATE (absolute trajectory error) vs ground truth; plot.

Only add SLAM source files you authored and have the right to publish.
