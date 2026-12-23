#!/usr/bin/env python3
"""Record every camera picture of a drive, colour and depth, on Gazebo's clock. Simulation only.

record_rgbd.py keeps a picture only every few centimetres, for the 3D map. This one keeps
them all. Pictures wait in memory while several threads write them, so a slow disk does not
lose any. Writes:

  <out>/rgb/<stamp>.png, depth/<stamp>.png   colour, and depth in 16-bit millimetres
  <out>/groundtruth.txt    t x y yaw of the robot, Gazebo's true position (only to score)
  <out>/odometry.txt       t x y yaw, where the robot itself thinks it is (wheels + IMU)
  <out>/quality.yaml       the quality mode and its settings

At the end it counts the pictures at 3 places (sent by Gazebo, arrived in ROS 2, saved), so a
loss shows where it happened. Run it with sim.launch.py already started; it stops after
`seconds` simulated seconds, or with Ctrl-C when seconds is 0:
  ros2 run ros2_car_bringup record_drive.py --ros-args -p out:=/home/dev/ws/data/drive1 -p seconds:=10.0
  python3 record_drive.py --selftest
"""
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import yaml

WRITERS = 4
MAX_WAITING = 300  # pictures in memory; 300 of 1280 x 960 are about 1.3 GB


def save_quality(node, out, timeout=15.0):
    """Ask the running simulation for its quality mode and write it with its settings to out."""
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import String
    got = []
    sub = node.create_subscription(String, '/quality', lambda m: got.append(m.data),
                                   QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    end = time.monotonic() + timeout
    while not got and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_subscription(sub)
    if not got:
        raise SystemExit('No quality mode on /quality. Is sim.launch.py running?')
    with open(os.path.expanduser('~/config/quality.yaml')) as f:
        settings = yaml.safe_load(f)[got[0]]
    with open(os.path.join(out, 'quality.yaml'), 'w') as f:
        yaml.safe_dump({'quality': got[0], **settings}, f, sort_keys=False)
    return settings


def check_stamps(stamps, fps):
    """(missing pictures, biggest distance in ms from an even beat) for stamps in seconds."""
    stamps = sorted(stamps)
    if len(stamps) < 2:
        return 0, 0.0
    steps = [round((b - a) * fps) for a, b in zip(stamps, stamps[1:])]
    missing = sum(max(0, n - 1) for n in steps)
    beat, worst = 0, 0.0
    for n, t in zip([0, *steps], stamps):
        beat += n
        worst = max(worst, abs(t - stamps[0] - beat / fps))
    return missing, worst * 1000


def selftest():
    even = [5 + i / 30 for i in range(300)]
    assert check_stamps(even, 30)[0] == 0 and check_stamps(even, 30)[1] < 0.001
    assert check_stamps(even[:100] + even[103:], 30)[0] == 3
    late = even.copy()
    late[50] += 0.004
    missing, worst = check_stamps(late, 30)
    assert missing == 0 and 3.9 < worst < 4.1
    assert check_stamps([], 30) == (0, 0.0)
    print('selftest ok')


def main():
    import cv2
    import numpy as np
    import rclpy
    from gz.msgs10.image_pb2 import Image as GzImage
    from gz.transport13 import Node as GzNode
    from nav_msgs.msg import Odometry
    from rclpy.parameter import Parameter
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import Image

    from drive_route import pose2d
    from record_rgbd import depth_to_mm

    # A stop signal only ends the loop below: ROS 2 must stay up until the pictures are saved.
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('record_drive', parameter_overrides=[Parameter('use_sim_time', value=True)])
    out = node.declare_parameter('out', '/home/dev/ws/data/drive').value
    seconds = node.declare_parameter('seconds', 0.0).value
    if os.path.exists(os.path.join(out, 'rgb')):
        raise SystemExit(f'{out} already holds a recording. Choose another folder.')
    for d in ('rgb', 'depth'):
        os.makedirs(os.path.join(out, d))
    settings = save_quality(node, out)
    fps = settings['fps']

    sent, arrived, saved = ({'rgb': set(), 'depth': set()} for _ in range(3))
    lock, waiting = threading.Lock(), threading.Semaphore(MAX_WAITING)
    writers = ThreadPoolExecutor(WRITERS)
    first = [None]  # stamp of the first recorded picture, ns
    seen = {}  # newest stamp of colour and depth before the recording starts
    started = [0.0]
    last_picture, last_save = [time.monotonic()], [0.0]

    def ns(stamp):
        return stamp.sec * 10**9 + stamp.nanosec

    def inside(t):
        """The recording runs from the first picture, `seconds` long."""
        if first[0] is None or t < first[0]:
            return False
        return seconds <= 0 or t < first[0] + round((seconds - 0.5 / fps) * 1e9)

    def on_gz(kind):
        def on_message(msg):
            with lock:
                sent[kind].add(msg.header.stamp.sec * 10**9 + msg.header.stamp.nsec)
        return on_message

    def write(kind, t, msg):
        try:
            if kind == 'rgb':
                a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
                picture = cv2.cvtColor(a.reshape(msg.height, msg.width, 3), cv2.COLOR_RGB2BGR)
            else:
                picture = depth_to_mm(np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width))
            # Fast compression: PNG loses nothing at any level, a high one only takes longer.
            if cv2.imwrite(os.path.join(out, kind, f'{t / 1e9:.6f}.png'), picture,
                           [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                with lock:
                    saved[kind].add(t)
                    last_save[0] = time.monotonic()
        finally:
            waiting.release()

    def on_picture(kind):
        def on_message(msg):
            t = ns(msg.header.stamp)
            last_picture[0] = time.monotonic()
            if first[0] is None:
                # Start at a new moment once both kinds come in, so colour and depth start together.
                if len(seen) == 2 and t > max(seen.values()):
                    first[0], started[0] = t, time.monotonic()
                seen[kind] = t
            if inside(t):
                arrived[kind].add(t)
                waiting.acquire()  # memory full: wait here instead of eating all of it
                writers.submit(write, kind, t, msg)
        return on_message

    def on_pose(file):
        def on_message(msg):
            t = ns(msg.header.stamp)
            if inside(t):
                file.write(f'{t / 1e9:.6f} ' + ' '.join(f'{v:.6f}' for v in pose2d(msg)) + '\n')
        return on_message

    gz = GzNode()
    gz.subscribe(GzImage, '/camera/image', on_gz('rgb'))
    gz.subscribe(GzImage, '/camera/depth_image', on_gz('depth'))
    time.sleep(1.0)
    truth = open(os.path.join(out, 'groundtruth.txt'), 'w')
    odometry = open(os.path.join(out, 'odometry.txt'), 'w')
    node.create_subscription(Odometry, '/ground_truth', on_pose(truth), 100)
    node.create_subscription(Odometry, '/odometry/filtered', on_pose(odometry), 100)
    node.create_subscription(Image, '/camera/image_raw', on_picture('rgb'), 100)
    node.create_subscription(Image, '/camera/depth/image_raw', on_picture('depth'), 100)

    # One simulated second extra, so late pictures still get in.
    while not stop.is_set() and (seconds <= 0 or first[0] is None or
                                 node.get_clock().now().nanoseconds < first[0] + (seconds + 1) * 1e9):
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.monotonic() - last_picture[0] > 60:
            print('FAIL  no picture for 60 s')
            break
    writers.shutdown()  # waits until every picture is on the disk
    took = last_save[0] - started[0]
    truth.close()
    odometry.close()
    if not saved['rgb']:
        print('FAIL  no pictures saved')
        return 1
    with lock:  # Gazebo keeps sending while we count
        sent_total = {kind: set(stamps) for kind, stamps in sent.items()}
    length = (max(saved['rgb']) - first[0]) / 1e9 + 1 / fps
    code = 0
    for kind in ('rgb', 'depth'):
        want = round(length * fps) if seconds <= 0 else round(seconds * fps)
        n_sent = sum(first[0] <= t <= max(saved['rgb']) for t in sent_total[kind])
        missing, worst = check_stamps([t / 1e9 for t in saved[kind]], fps)
        code |= len(saved[kind]) != want
        print(f'{kind:<6} wanted {want}, sent by Gazebo {n_sent}, arrived in ROS 2 {len(arrived[kind])}, '
              f'saved {len(saved[kind])}, gaps {missing}, most uneven stamp {worst:.2f} ms')
    print(f'{length:.2f} simulated seconds took {took:.1f} real seconds, saving included: '
          f'{took / length:.2f} per recorded second')
    return code


if __name__ == '__main__':
    code = selftest() if '--selftest' in sys.argv else main()
    sys.stdout.flush()
    os._exit(code or 0)  # a normal exit crashes: Gazebo's listener thread is still running
