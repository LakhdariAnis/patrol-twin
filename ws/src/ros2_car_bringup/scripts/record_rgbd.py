#!/usr/bin/env python3
"""Record the RGB-D camera as a TUM RGB-D dataset for the 3D map steps (step 302). Simulation only.

Pairs each colour picture with the depth picture of the same moment (within 20 ms) and keeps it
only when the camera has moved 5 cm or turned 3 degrees since the last kept frame. Writes:

  <out>/rgb/<stamp>.png      colour picture
  <out>/depth/<stamp>.png    depth, 16-bit, millimetres (0 = no reading)
  <out>/rgb.txt, depth.txt, associations.txt
  <out>/slam_poses.txt       camera optical frame in `map`, from TF (AMCL): t x y z qx qy qz qw
  <out>/groundtruth.txt      the same camera pose from Gazebo's /ground_truth (only to score)
  <out>/quality.yaml         the quality mode of the simulation and its settings
  <out>/camera.yaml          fx fy cx cy width height depth_scale, from /camera/camera_info

Gazebo's world frame is the map frame: the car spawns at the world origin and the map was made
from there (worlds/pump_room.yaml). Run it next to localization.launch.py, stop it with Ctrl-C:
  ros2 run ros2_car_bringup record_rgbd.py --ros-args -p out:=/home/dev/ws/data/map3d/full
  python3 record_rgbd.py --selftest
"""
import math
import os
import sys
from collections import deque

import numpy as np

# Optical frame (z forward, x right, y down) seen from camera_link (x forward, y left, z up).
OPTICAL = np.array([-0.5, 0.5, -0.5, 0.5])  # qx qy qz qw


def quat_mul(a, b):
    """Hamilton product of two xyzw quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def quat_rotate(q, v):
    """Turn vector v by quaternion q."""
    q = np.asarray(q, float)
    return quat_mul(quat_mul(q, [*v, 0.0]), q * [-1, -1, -1, 1])[:3]


def compose(p1, q1, p2, q2):
    """Pose 2 (given in frame 1) expressed in the parent of frame 1."""
    return np.asarray(p1) + quat_rotate(q1, p2), quat_mul(q1, q2)


def moved_enough(p0, q0, p1, q1, dist=0.05, deg=3.0):
    """True when the camera moved `dist` metres or turned `deg` degrees from pose 0."""
    turn = 2 * math.degrees(math.acos(min(1.0, abs(float(np.dot(q0, q1))))))
    return float(np.linalg.norm(np.subtract(p1, p0))) >= dist or turn >= deg


def depth_to_mm(depth_m):
    """32-bit metres -> 16-bit millimetres; no reading (inf, nan, <= 0) becomes 0."""
    d = np.nan_to_num(depth_m.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(np.round(d * 1000.0), 0, 65535).astype(np.uint16)


def nearest(items, t, tol):
    """The (stamp, value) in items closest to stamp t, or None if none is within tol seconds."""
    best = min(items, key=lambda it: abs(it[0] - t), default=None)
    return best if best is not None and abs(best[0] - t) <= tol else None


def tf_pose(tf):
    """(position, xyzw quaternion) of a TransformStamped."""
    t, r = tf.transform.translation, tf.transform.rotation
    return np.array([t.x, t.y, t.z]), np.array([r.x, r.y, r.z, r.w])


def odom_pose(msg):
    """(position, xyzw quaternion) of an Odometry message."""
    p, o = msg.pose.pose.position, msg.pose.pose.orientation
    return np.array([p.x, p.y, p.z]), np.array([o.x, o.y, o.z, o.w])


def optical_pose(base, cam_offset):
    """Pose of the camera optical frame, from the pose of base_link and base_link -> camera_link."""
    return compose(*compose(*base, *cam_offset), [0, 0, 0], OPTICAL)


def save_camera(msg, out):
    """Write camera.yaml from a CameraInfo message, once."""
    import yaml
    path = os.path.join(out, 'camera.yaml')
    if not os.path.exists(path):
        with open(path, 'w') as f:
            yaml.safe_dump({'fx': float(msg.k[0]), 'fy': float(msg.k[4]), 'cx': float(msg.k[2]),
                            'cy': float(msg.k[5]), 'width': msg.width, 'height': msg.height,
                            'depth_scale': 1000.0}, f)


def association_line(name):
    return f'{name} rgb/{name}.png {name} depth/{name}.png\n'


def pose_line(name, p, q):
    return name + ' ' + ' '.join(f'{v:.6f}' for v in (*p, *q)) + '\n'


def selftest():
    # camera_link looking along +x: the optical z axis must point along +x, optical y down.
    p, q = compose([1.0, 2.0, 0.0], [0, 0, 0, 1], [0, 0, 0], OPTICAL)
    assert np.allclose(quat_rotate(q, [0, 0, 1]), [1, 0, 0])
    assert np.allclose(quat_rotate(q, [0, 1, 0]), [0, 0, -1])
    # Car turned 90 deg left: a camera 0.24 m ahead sits at +y, looking along +y.
    yaw90 = [0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)]
    p, q = compose([0, 0, 0], yaw90, [0.24, 0, 0.42], [0, 0, 0, 1])
    assert np.allclose(p, [0, 0.24, 0.42])
    assert np.allclose(quat_rotate(quat_mul(q, OPTICAL), [0, 0, 1]), [0, 1, 0])
    # Keyframe gate.
    ident = np.array([0, 0, 0, 1.0])
    yaw = lambda d: np.array([0, 0, math.sin(math.radians(d) / 2), math.cos(math.radians(d) / 2)])
    assert not moved_enough([0, 0, 0], ident, [0.04, 0, 0], yaw(2.9))
    assert moved_enough([0, 0, 0], ident, [0.05, 0, 0], ident)
    assert moved_enough([0, 0, 0], ident, [0, 0, 0], yaw(3.1))
    assert moved_enough([0, 0, 0], ident, [0, 0, 0], -yaw(3.1))  # same turn, other quaternion sign
    # Depth conversion.
    d = np.array([[1.2344, np.inf], [np.nan, 70.0]], np.float32)
    assert depth_to_mm(d).tolist() == [[1234, 0], [0, 65535]]
    # Pairing.
    assert nearest([(1.0, 'a'), (1.05, 'b')], 1.04, 0.02)[1] == 'b'
    assert nearest([(1.0, 'a')], 1.03, 0.02) is None
    print('selftest ok')


def main():
    import cv2
    import rclpy
    from cv_bridge import CvBridge
    from nav_msgs.msg import Odometry
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_ros import Buffer, TransformListener

    from record_drive import save_quality

    def stamp(msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    class Recorder(Node):
        def __init__(self):
            super().__init__('record_rgbd', parameter_overrides=[Parameter('use_sim_time', value=True)])
            self.out = self.declare_parameter('out', '/home/dev/ws/data/map3d/full').value
            self.dist = self.declare_parameter('min_dist', 0.05).value  # m
            self.deg = self.declare_parameter('min_turn', 3.0).value  # degrees
            cam = self.declare_parameter('camera', '/camera').value  # topic prefix (pilot: /mast, /testcam)
            self.frame = self.declare_parameter('frame', 'camera_link').value
            self.tol = 0.02  # s, RGB-depth pairing and ground-truth matching
            for d in ('rgb', 'depth'):
                os.makedirs(os.path.join(self.out, d), exist_ok=True)
            save_quality(self, self.out)
            self.files = {}
            for name, head in (('rgb', '# color images\n# timestamp filename\n'),
                               ('depth', '# depth maps, 16-bit png, millimetres\n# timestamp filename\n'),
                               ('associations', ''),
                               ('slam_poses', '# camera optical frame in map, from AMCL (TF)\n# timestamp tx ty tz qx qy qz qw\n'),
                               ('groundtruth', '# camera optical frame, Gazebo /ground_truth (world = map)\n# timestamp tx ty tz qx qy qz qw\n')):
                f = open(os.path.join(self.out, f'{name}.txt'), 'w')
                f.write(head)
                self.files[name] = f
            self.bridge = CvBridge()
            self.tf = Buffer()
            TransformListener(self.tf, self)
            self.rgb, self.depth, self.truth = deque(maxlen=30), deque(maxlen=30), deque(maxlen=200)
            self.pending = deque()
            self.cam_offset = None  # base_link -> camera_link, from the URDF via TF
            self.last = None
            self.count = 0
            self.create_subscription(Image, f'{cam}/image_raw', lambda m: self.on_image(m, self.rgb, self.depth), 10)
            self.create_subscription(Image, f'{cam}/depth/image_raw', lambda m: self.on_image(m, self.depth, self.rgb), 10)
            self.create_subscription(CameraInfo, f'{cam}/camera_info', lambda m: save_camera(m, self.out), 1)
            self.create_subscription(Odometry, '/ground_truth', self.on_truth, 50)
            self.create_timer(0.05, self.flush)

        def on_truth(self, msg):
            self.truth.append((stamp(msg), odom_pose(msg)))

        def on_image(self, msg, mine, other):
            t = stamp(msg)
            match = nearest(other, t, self.tol)
            if match is None:
                mine.append((t, msg))
                return
            other.remove(match)
            rgb, depth = (msg, match[1]) if mine is self.rgb else (match[1], msg)
            self.pending.append((t, rgb, depth))

        def flush(self):
            """Save pairs once TF and the true pose for their moment have arrived."""
            if self.cam_offset is None:
                try:
                    self.cam_offset = tf_pose(self.tf.lookup_transform('base_link', self.frame, Time()))
                except Exception:
                    return
            while self.pending:
                t, rgb, depth = self.pending[0]
                try:
                    slam = compose(*tf_pose(self.tf.lookup_transform('map', self.frame, rgb.header.stamp)),
                                   [0, 0, 0], OPTICAL)
                    truth = nearest(self.truth, t, self.tol)
                    if truth is None:
                        raise LookupError('no true pose yet')
                except Exception:
                    if self.get_clock().now().nanoseconds * 1e-9 - t > 2.0:
                        self.pending.popleft()  # TF never caught up: drop it
                        continue
                    return
                self.pending.popleft()
                if self.last is not None and not moved_enough(*self.last, *slam, self.dist, self.deg):
                    continue
                self.last = slam
                self.save(t, rgb, depth, slam, optical_pose(truth[1], self.cam_offset))

        def save(self, t, rgb, depth, slam, truth):
            name = f'{t:.6f}'
            cv2.imwrite(os.path.join(self.out, 'rgb', name + '.png'),
                        self.bridge.imgmsg_to_cv2(rgb, 'bgr8'))
            cv2.imwrite(os.path.join(self.out, 'depth', name + '.png'),
                        depth_to_mm(self.bridge.imgmsg_to_cv2(depth, '32FC1')))
            f = self.files
            f['rgb'].write(f'{name} rgb/{name}.png\n')
            f['depth'].write(f'{name} depth/{name}.png\n')
            f['associations'].write(association_line(name))
            for key, (p, q) in (('slam_poses', slam), ('groundtruth', truth)):
                f[key].write(pose_line(name, p, q))
            for fh in f.values():
                fh.flush()
            self.count += 1
            if self.count % 100 == 0:
                self.get_logger().info(f'{self.count} frames')

    rclpy.init()
    node = Recorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:  # every line is already flushed; this only closes the files
        for fh in node.files.values():
            fh.close()
        print(f'{node.count} frames in {node.out}')


if __name__ == '__main__':
    selftest() if '--selftest' in sys.argv else main()
