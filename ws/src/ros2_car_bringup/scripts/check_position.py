#!/usr/bin/env python3
"""Measures how far the robot's own idea of its place is from Gazebo's true position, while it drives.

Its own idea is the transform map -> base_link: from AMCL with localization.launch.py, from slam_toolbox with
mapping.launch.py. The true position is only for this score; nothing here goes back to the robot. Start it before
the drive; scripts/room_map.sh does all of it. A stop signal (Ctrl-C) ends it, prints the errors and writes:

  <out>/position.txt   10 times per simulated second: t, true x y yaw, own x y yaw (metres, radians)
  <out>/drive.npz      the same as `rows`, a lidar scan every half second (`scan_t`, `scans`, `angles`), and
                       the map that slam_toolbox draws, about every 2 s (`map_t`, `map_<i>`, `map_at_<i>`)

  check_position.py <out>        inside the container, next to a running simulation
  check_position.py --selftest
"""
import math
import os
import signal
import sys
import threading

import numpy as np

EVERY = 0.1  # s between two compared moments
LATE = 1.0  # s that a moment waits for the robot's own idea of it


def wrap(a):
    """Angles in -pi..pi."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def errors(rows):
    """Metres and degrees between the true and the own place of every row."""
    rows = np.asarray(rows, float)
    return np.hypot(rows[:, 4] - rows[:, 1], rows[:, 5] - rows[:, 2]), np.abs(np.degrees(wrap(rows[:, 6] - rows[:, 3])))


def driving(rows):
    """Only the rows from the first to the last movement: standing at the start would make the mean look better."""
    rows = np.asarray(rows, float)
    moved = np.hypot(*np.diff(rows[:, 1:3], axis=0).T) + np.abs(wrap(np.diff(rows[:, 3]))) > 0.002
    if not moved.any():
        return rows[:0]
    first, last = np.flatnonzero(moved)[[0, -1]]
    return rows[first:last + 2]


def table(rows):
    metres, degrees = errors(rows)
    worst = rows[int(metres.argmax())]
    lines = [f'{name:<8} mean {e.mean():.3f}  90% under {np.percentile(e, 90):.3f}  worst {e.max():.3f}'
             for name, e in (('metres', metres), ('degrees', degrees))]
    return '\n'.join(lines + [f'worst place: true x {worst[1]:.2f}, y {worst[2]:.2f}, after {worst[0] - rows[0][0]:.0f} s'])


def selftest():
    # 3-4-5 triangle, and a turn across the jump from +180 to -180 degrees.
    metres, degrees = errors([[0, 1, 1, math.radians(179), 1.3, 1.4, math.radians(-179)]])
    assert abs(metres[0] - 0.5) < 1e-9 and abs(degrees[0] - 2) < 1e-9
    # Stands 5 moments, drives 10, stands 5: only the drive counts.
    x = np.r_[np.zeros(5), np.arange(10) * 0.03, np.full(5, 0.27)]
    rows = np.zeros((20, 7))
    rows[:, 0], rows[:, 1] = np.arange(20) * EVERY, x
    assert len(driving(rows)) == 10 and driving(rows)[-1, 1] == 0.27
    assert len(driving(rows[:5])) == 0
    print('selftest ok')


def main():
    import rclpy
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from rclpy.signals import SignalHandlerOptions
    from rclpy.time import Time
    from sensor_msgs.msg import LaserScan
    from tf2_ros import Buffer, TransformException, TransformListener

    from drive_route import pose2d

    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    # A stop signal only ends the loop below. With ROS 2's own handler a stop at a bad moment lost the whole drive.
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node('check_position', parameter_overrides=[Parameter('use_sim_time', value=True)])
    tf = Buffer()
    TransformListener(tf, node)
    waiting, rows, unknown, scans, maps, angles = [], [], [], [], [], []

    def seconds(stamp):
        return stamp.sec + stamp.nanosec * 1e-9

    def on_truth(msg):
        t = seconds(msg.header.stamp)
        if not waiting or t >= seconds(waiting[-1].header.stamp) + EVERY - 1e-6:
            waiting.append(msg)
        # Ask for the robot's own idea of a moment a little later, when it has arrived for sure.
        while waiting and t - seconds(waiting[0].header.stamp) > LATE:
            old = waiting.pop(0)
            try:
                p = tf.lookup_transform('map', 'base_link', Time.from_msg(old.header.stamp)).transform
            except TransformException:
                unknown.append(seconds(old.header.stamp))
                continue
            q = p.rotation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
            rows.append((seconds(old.header.stamp), *pose2d(old), p.translation.x, p.translation.y, yaw))

    def on_scan(msg):
        t = seconds(msg.header.stamp)
        if not scans or t >= scans[-1][0] + 0.5 - 1e-6:
            scans.append((t, np.array(msg.ranges, np.float32)))
            angles[:] = [msg.angle_min + i * msg.angle_increment for i in range(len(msg.ranges))]

    def on_map(msg):
        t = node.get_clock().now().nanoseconds * 1e-9
        if not maps or t >= maps[-1][0] + 2:
            at = msg.info.origin.position
            maps.append((t, np.array(msg.data, np.int8).reshape(msg.info.height, msg.info.width),
                         (at.x, at.y, msg.info.resolution)))

    node.create_subscription(Odometry, '/ground_truth', on_truth, 100)
    node.create_subscription(LaserScan, '/scan', on_scan, 10)
    node.create_subscription(OccupancyGrid, '/map', on_map, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    while not stop.is_set():
        rclpy.spin_once(node, timeout_sec=0.5)
    drive = driving(rows) if len(rows) > 1 else []
    if not len(drive):
        print(f'FAIL  no drive with a known place on the map ({len(rows)} moments, {len(unknown)} without)')
        return 1
    np.savetxt(os.path.join(out, 'position.txt'), drive, fmt='%.6f', header='t true_x true_y true_yaw own_x own_y own_yaw')
    np.savez_compressed(os.path.join(out, 'drive.npz'), rows=drive, angles=angles,
                        scan_t=[t for t, _ in scans], scans=[s for _, s in scans], map_t=[t for t, *_ in maps],
                        **{f'map_{i}': m for i, (_, m, _) in enumerate(maps)},
                        **{f'map_at_{i}': at for i, (*_, at) in enumerate(maps)})
    lost = sum(t > drive[0][0] for t in unknown)
    length = np.hypot(*np.diff(drive[:, 1:3], axis=0).T).sum()
    print(f'{len(drive)} moments compared over {length:.1f} m and {drive[-1][0] - drive[0][0]:.0f} s, '
          f'{lost} without an own place')
    print(table(drive))
    return int(lost > 0)


if __name__ == '__main__':
    selftest()
    if '--selftest' not in sys.argv:
        sys.exit(main())
