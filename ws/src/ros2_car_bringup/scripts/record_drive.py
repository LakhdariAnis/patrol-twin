#!/usr/bin/env python3
"""Record every camera picture of a drive, colour and depth, on Gazebo's clock. Simulation only.

record_rgbd.py keeps a picture only every few centimetres, for the 3D map. This one keeps
them all. Pictures wait in memory while several threads write them, so a slow disk does not
lose any. Writes:

  <out>/rgb/<stamp>.png, depth/<stamp>.png   colour, and depth in 16-bit millimetres
  <out>/associations.txt   which colour and depth picture belong together
  <out>/camera.yaml        the lens: fx fy cx cy width height depth_scale
  <out>/groundtruth.txt    camera pose at each picture, Gazebo's true position (only to score)
  <out>/slam_poses.txt     camera pose at each picture as the robot believes it (AMCL), only with own_place:=true
  <out>/odometry.txt       t x y yaw, where the robot itself thinks it is (wheels + IMU)
  <out>/quality.yaml       the quality mode and its settings

This is the layout that gs/train.py and gs/change_detect.py read.

At the end it counts the pictures at 3 places (sent by Gazebo, arrived in ROS 2, saved), so a
loss shows where it happened. Exit code 1 when a picture is missing; only a single colour or
depth picture too many at the very end is dropped instead, see end_together(). Run it with
sim.launch.py already started; it stops after `seconds` simulated seconds, or with Ctrl-C when
seconds is 0:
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

TRUTH_HEAD = '''# ONLY FOR SCORING: this is Gazebo's perfect position. The detector must never use it.
# camera optical frame, Gazebo /ground_truth (world = map)
# timestamp tx ty tz qx qy qz qw
'''
OWN_HEAD = '''# camera optical frame in map, where the robot thinks it is (AMCL, TF)
# timestamp tx ty tz qx qy qz qw
'''
WRITERS = 4
MAX_WAITING = 300  # pictures in memory; 300 of 1280 x 960 are about 1.3 GB


def save_quality(node, out, timeout=15.0):
    """Ask the running simulation for its quality mode and write it with its settings to out.

    /quality says "<mode> <fps>"; fps 0 means the normal fps of the mode.
    """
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
        mode, fps = got[0].split()
        settings = yaml.safe_load(f)[mode]
    settings.pop('record_fps', None)  # fps below is what this recording really has
    settings['fps'] = int(fps) or settings['fps']
    with open(os.path.join(out, 'quality.yaml'), 'w') as f:
        yaml.safe_dump({'quality': mode, **settings}, f, sort_keys=False)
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


def end_together(rgb, depth, fps):
    """Compare the stamps (s) of the colour and depth pictures of a recording.

    Stopping can fall between a colour picture and its depth picture. So both kinds end at the
    last moment that both have, and one picture after it may be dropped. All else that is
    missing is a fault. Returns (complete moments, [(kind, stamp)] to drop, [faults]).
    """
    rgb, depth = set(rgb), set(depth)
    both = sorted(rgb & depth)
    if not both:
        return [], [], ['no moment has both colour and depth']
    late = [(kind, t) for kind, stamps in (('rgb', rgb), ('depth', depth)) for t in stamps if t > both[-1]]
    alone = sum(t < both[-1] for t in rgb ^ depth)
    gaps = check_stamps(rgb | depth, fps)[0]
    faults = []
    if len(late) > 1:
        faults.append(f'{len(late)} pictures without a partner at the end')
    if alone:
        faults.append(f'{alone} pictures without a partner before the end')
    if gaps:
        faults.append(f'{gaps} moments missing in both colour and depth')
    return both, late if len(late) == 1 else [], faults


def selftest():
    even = [5 + i / 30 for i in range(300)]
    assert check_stamps(even, 30)[0] == 0 and check_stamps(even, 30)[1] < 0.001
    assert check_stamps(even[:100] + even[103:], 30)[0] == 3
    late = even.copy()
    late[50] += 0.004
    missing, worst = check_stamps(late, 30)
    assert missing == 0 and 3.9 < worst < 4.1
    assert check_stamps([], 30) == (0, 0.0)
    t = [5 + i / 10 for i in range(50)]
    assert end_together(t, t, 10) == (t, [], [])
    assert end_together(t[:-1], t, 10) == (t[:-1], [('depth', t[-1])], [])
    assert end_together(t, t[:-1], 10) == (t[:-1], [('rgb', t[-1])], [])
    assert end_together(t[:20] + t[21:], t[:20] + t[21:], 10)[2]  # the whole moment is gone
    assert end_together(t, t[:20] + t[21:], 10)[2]  # only the depth picture is gone
    assert end_together(t, t[1:], 10)[2]  # the very first depth picture is gone
    assert end_together(t[:-2] + t[-1:], t[:-2], 10)[2]  # one too many, after a gap
    both, drop, faults = end_together(t, t[:-2], 10)  # two missing at the end
    assert both == t[:-2] and not drop and faults
    assert end_together(t, [], 10)[2]
    print('selftest ok')


def main():
    from bisect import bisect

    import cv2
    import numpy as np
    import rclpy
    from gz.msgs10.image_pb2 import Image as GzImage
    from gz.transport13 import Node as GzNode
    from nav_msgs.msg import Odometry
    from rclpy.duration import Duration
    from rclpy.parameter import Parameter
    from rclpy.signals import SignalHandlerOptions
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_ros import Buffer, TransformException, TransformListener

    from drive_route import pose2d
    from record_rgbd import (OPTICAL, association_line, compose, depth_to_mm, nearest, odom_pose, optical_pose, pose_line,
                             save_camera, tf_pose)

    # A stop signal only ends the loop below: ROS 2 must stay up until the pictures are saved.
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('record_drive', parameter_overrides=[Parameter('use_sim_time', value=True)])
    out = node.declare_parameter('out', '/home/dev/ws/data/drive').value
    seconds = node.declare_parameter('seconds', 0.0).value
    own_place = node.declare_parameter('own_place', False).value  # needs AMCL, see localization.launch.py
    if os.path.exists(os.path.join(out, 'rgb')):
        raise SystemExit(f'{out} already holds a recording. Choose another folder.')
    for d in ('rgb', 'depth'):
        os.makedirs(os.path.join(out, d))
    settings = save_quality(node, out)
    fps = settings['fps']

    sent, arrived, saved = ({'rgb': set(), 'depth': set()} for _ in range(3))
    lock, waiting = threading.Lock(), threading.Semaphore(MAX_WAITING)
    writers = ThreadPoolExecutor(WRITERS)
    first, end = [None], [None]  # stamps of the first and (after a stop) the last picture, ns
    seen = {}  # newest stamp of colour and depth before the recording starts
    started = [0.0]
    # Real time. Before the first picture Gazebo has to load the room, and with own_place AMCL has to wake up.
    last_picture, last_save = [time.monotonic()], [0.0]

    def ns(stamp):
        return stamp.sec * 10**9 + stamp.nanosec

    def knows_place(t):
        return tf.can_transform('map', 'camera_link', Time(nanoseconds=t))

    def inside(t):
        """The recording runs from the first picture, `seconds` long."""
        if first[0] is None or t < first[0] or (end[0] is not None and t > end[0]):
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
            if first[0] is None:
                # Start at a new moment once both kinds, the lens and the true position come in, so
                # that everything is there from the first picture on.
                if (len(seen) == 2 and t > max(seen.values()) and truth and truth[0][0] <= t / 1e9
                        and os.path.exists(os.path.join(out, 'camera.yaml'))
                        and (not own_place or knows_place(min(seen.values())))):
                    first[0], started[0] = t, time.monotonic()
                seen[kind] = t
            if inside(t):
                arrived[kind].add(t)
                last_picture[0] = time.monotonic()
                waiting.acquire()  # memory full: wait here instead of eating all of it
                writers.submit(write, kind, t, msg)
        return on_message

    def on_odometry(msg):
        t = ns(msg.header.stamp)
        if inside(t):
            odometry.write(f'{t / 1e9:.6f} ' + ' '.join(f'{v:.6f}' for v in pose2d(msg)) + '\n')

    gz = GzNode()
    gz.subscribe(GzImage, '/camera/image', on_gz('rgb'))
    gz.subscribe(GzImage, '/camera/depth_image', on_gz('depth'))
    time.sleep(1.0)
    truth = []  # (stamp in s, pose of base_link)
    tf = Buffer(cache_time=Duration(seconds=36000))  # the whole drive: the places are looked up at the end
    TransformListener(tf, node)
    odometry = open(os.path.join(out, 'odometry.txt'), 'w')
    node.create_subscription(Odometry, '/ground_truth',
                             lambda m: truth.append((ns(m.header.stamp) / 1e9, odom_pose(m))), 100)
    node.create_subscription(Odometry, '/odometry/filtered', on_odometry, 100)
    node.create_subscription(CameraInfo, '/camera/camera_info', lambda m: save_camera(m, out), 1)
    node.create_subscription(Image, '/camera/image_raw', on_picture('rgb'), 100)
    node.create_subscription(Image, '/camera/depth/image_raw', on_picture('depth'), 100)

    silent = False
    # One simulated second extra, so late pictures still get in.
    while not stop.is_set() and (seconds <= 0 or first[0] is None or
                                 node.get_clock().now().nanoseconds < first[0] + (seconds + 1) * 1e9):
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.monotonic() - last_picture[0] > (60 if first[0] else 180):
            silent = True
            break
    # Stopped: pictures and the true position of the last moment may still be on their way.
    # Wait for them, at most 10 s.
    if first[0] is not None:
        end[0] = max(arrived['rgb'] | arrived['depth'])
        late = time.monotonic() + 10
        while ((end[0] not in arrived['rgb'] & arrived['depth'] or truth[-1][0] < end[0] / 1e9
                or (own_place and not knows_place(end[0])))
               and time.monotonic() < late):
            rclpy.spin_once(node, timeout_sec=0.1)
    writers.shutdown()  # waits until every picture is on the disk
    took = last_save[0] - started[0]
    odometry.close()
    # Leave ROS 2 before the hard exit at the end of this file: without it, a later recorder in
    # the same simulation sometimes hung while reading a message.
    node.destroy_node()
    rclpy.shutdown()
    if not saved['rgb']:
        print('FAIL  no pictures saved: colour, depth, lens or true position did not come')
        return 1
    with lock:  # Gazebo keeps sending while we count
        sent_total = {kind: set(stamps) for kind, stamps in sent.items()}
    # Judge what is really on the disk.
    disk = {kind: {float(name[:-4]) for name in os.listdir(os.path.join(out, kind))} for kind in saved}
    moments, drop, faults = end_together(disk['rgb'], disk['depth'], fps)
    for kind, t in drop:
        os.remove(os.path.join(out, kind, f'{t:.6f}.png'))
        print(f'Dropped the {kind} picture at {t:.3f} s: the stop came before its partner')
    if not moments:
        print(f'FAIL  {faults[0]}')
        return 1
    length = moments[-1] - moments[0] + 1 / fps
    for kind in ('rgb', 'depth'):
        n_sent = sum(first[0] <= t <= round(moments[-1] * 1e9) for t in sent_total[kind])
        worst = check_stamps(disk[kind], fps)[1]
        print(f'{kind:<6} sent by Gazebo {n_sent}, arrived in ROS 2 {len(arrived[kind])}, '
              f'saved {len(disk[kind])}, most uneven stamp {worst:.2f} ms')
        if len(disk[kind]) != len(arrived[kind]):
            faults.append(f'{len(arrived[kind]) - len(disk[kind])} {kind} pictures arrived but are not on the disk')
    if silent:
        faults.append('no new picture for 60 s')
    if seconds > 0 and len(moments) != round(seconds * fps):
        faults.append(f'{len(moments)} moments instead of {round(seconds * fps)}')

    try:
        cam_offset = tf_pose(tf.lookup_transform('base_link', 'camera_link', Time()))
    except Exception as e:
        print(f'FAIL  where the camera sits on the robot is unknown: {e}')
        return 1
    if not os.path.exists(os.path.join(out, 'camera.yaml')):
        faults.append('no camera.yaml, because /camera/camera_info is silent')
    truth_t, poses = [t for t, _ in truth], 0
    with (open(os.path.join(out, 'associations.txt'), 'w') as pairs,
          open(os.path.join(out, 'groundtruth.txt'), 'w') as true_poses):
        true_poses.write(TRUTH_HEAD)
        for t in moments:
            pairs.write(association_line(f'{t:.6f}'))
            i = bisect(truth_t, t)
            # Gazebo gives 50 poses per second: exactly on each picture at 10 per second, up to
            # 10 ms beside it at 30.
            pose = nearest(truth[max(0, i - 1):i + 1], t, 0.02)
            if pose:
                true_poses.write(pose_line(f'{t:.6f}', *optical_pose(pose[1], cam_offset)))
                poses += 1
    if poses != len(moments):
        faults.append(f'{len(moments) - poses} pictures without a true position')
    if own_place:
        known = 0
        with open(os.path.join(out, 'slam_poses.txt'), 'w') as own_poses:
            own_poses.write(OWN_HEAD)
            for t in moments:
                try:
                    place = tf_pose(tf.lookup_transform('map', 'camera_link', Time(nanoseconds=round(t * 1e6) * 1000)))
                except TransformException:
                    continue
                own_poses.write(pose_line(f'{t:.6f}', *compose(*place, [0, 0, 0], OPTICAL)))
                known += 1
        print(f'{known} of {len(moments)} pictures with the robot\'s own idea of its place')
        if known != len(moments):
            faults.append(f'{len(moments) - known} pictures without the robot\'s own place')

    print(f'{len(moments)} complete moments at {fps} per second, {poses} with a true position')
    print(f'{length:.2f} simulated seconds took {took:.1f} real seconds, saving included: '
          f'{took / length:.2f} per recorded second')
    for fault in faults:
        print(f'FAIL  {fault}')
    return int(bool(faults))


if __name__ == '__main__':
    code = selftest() if '--selftest' in sys.argv else main()
    sys.stdout.flush()
    os._exit(code or 0)  # a normal exit crashes: Gazebo's listener thread is still running
