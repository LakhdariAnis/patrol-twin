#!/usr/bin/env python3
"""Measure how fast the simulation runs while camera, depth and lidar are being read.

Prints the average real-time factor over 60 s (simulated seconds per real second:
1.0 = as fast as real life; Gazebo never runs faster than that by itself) and how
many messages of each sensor arrived per simulated second.
Start it through scripts/measure_speed.sh, which also starts the simulation.
"""
import os
import sys
import time

WINDOW, LIMIT = 5.0, 180.0  # s: length of one steadiness check, longest wait for a steady run


def is_steady(factors):
    """True when the last 3 real-time factors are within 0.05 of each other."""
    last = factors[-3:]
    return len(last) == 3 and min(last) > 0 and max(last) - min(last) <= 0.05


def selftest():
    assert not is_steady([])
    assert not is_steady([1.0, 1.0])
    assert not is_steady([0.0, 0.0, 0.0])  # nothing runs
    assert not is_steady([0.5, 0.9, 0.9])
    assert is_steady([0.2, 0.9, 0.93, 0.91])
    print('selftest ok')


def main():
    import rclpy
    from gz.msgs10.world_stats_pb2 import WorldStatistics
    from gz.transport13 import Node as GzNode
    from sensor_msgs.msg import Image, LaserScan

    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
    count = {'camera': 0, 'depth': 0, 'lidar': 0}
    clock = {}

    def on_stats(msg):
        clock['now'] = (msg.sim_time.sec + msg.sim_time.nsec * 1e-9, time.monotonic())

    def reader(name):
        def on_message(_):
            count[name] += 1
        return on_message

    rclpy.init()
    node = rclpy.create_node('measure_speed')
    node.create_subscription(Image, '/camera/image_raw', reader('camera'), 10)
    node.create_subscription(Image, '/camera/depth/image_raw', reader('depth'), 10)
    node.create_subscription(LaserScan, '/scan', reader('lidar'), 10)
    gz = GzNode()
    gz.subscribe(WorldStatistics, '/stats', on_stats)

    def run(duration):
        """Read the sensors for `duration` real seconds. Returns (real-time factor, simulated s, messages)."""
        first, before = clock.get('now'), dict(count)
        end = time.monotonic() + duration
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
        last = clock.get('now')
        if first is None or last[1] <= first[1]:
            return 0.0, 0.0, {k: 0 for k in count}
        sim = last[0] - first[0]
        return sim / (last[1] - first[1]), sim, {k: count[k] - before[k] for k in count}

    factors, start, got = [], time.monotonic(), {}
    while not (is_steady(factors) and all(got.values())):
        if time.monotonic() - start > LIMIT:
            print(f'FAIL  not steady after {LIMIT:.0f} s. Real-time factors: '
                  f'{[round(f, 2) for f in factors]}, last messages: {got}')
            return 1
        factor, _, got = run(WINDOW)
        factors.append(factor)
    print(f'Steady after {time.monotonic() - start:.0f} s, measuring {seconds:.0f} s', flush=True)

    factor, sim, got = run(seconds)
    if not all(got.values()):
        print(f'FAIL  a sensor went silent: {got}')
        return 1
    print(f'Average real-time factor: {factor:.3f}')
    for name, n in got.items():
        print(f'{name:<7} {n / sim:5.1f} messages per simulated second')
    return 0


if __name__ == '__main__':
    code = selftest() if '--selftest' in sys.argv else main()
    sys.stdout.flush()
    os._exit(code or 0)  # a normal exit crashes: Gazebo's listener thread is still running
