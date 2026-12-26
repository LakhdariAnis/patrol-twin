#!/usr/bin/env python3
"""Drives the patrol route with Nav2. The robot steers by its own idea of where it is (AMCL), like a real one.

Gazebo's true position is not used here at all; drive_route.py is the script that uses it. For each corner of the
route: Nav2's controller follows the straight line to it, then Nav2's spin makes the slow full turn (spin: true) and
the turn towards the next corner. The lines come from the route, not from Nav2's planner: low things such as the
tool cart are free floor on the map, so a planned short cut could hit them. Only the route itself is checked.

Start it with nav.launch.py already running, with the same run file, because the speeds are set there:
  ros2 run ros2_car_bringup patrol_route.py --ros-args -p run:=/home/dev/ws/data/runs/tune_12.yaml
  ros2 run ros2_car_bringup patrol_route.py --ros-args -p route:=short_route
  python3 patrol_route.py --selftest
Exit code 0 when it is back at the last corner, 1 when it did not arrive.
"""
import math
import os
import sys
import time

import yaml

STEP = 0.05  # m between the points of a line, as fine as the map
TRIES = 3  # per line or turn; Nav2 gives up on a short hiccup too
READY = 120  # real seconds that Nav2 may need to wake up


def wrap(a):
    """Angle in -pi..pi."""
    return math.atan2(math.sin(a), math.cos(a))


def line(start, end, at):
    """Points (x, y) from the place on the line start-end that is nearest to `at`, up to end."""
    (ax, ay), (bx, by) = start, end
    length = math.dist(start, end)
    done = max(0.0, min(length, ((at[0] - ax) * (bx - ax) + (at[1] - ay) * (by - ay)) / length)) if length else 0.0
    n = max(1, math.ceil((length - done) / STEP))
    shares = [(done + (length - done) * i / n) / length if length else 1.0 for i in range(n + 1)]
    return [(ax + (bx - ax) * s, ay + (by - ay) * s) for s in shares]


def selftest():
    points = line((0, 0), (2, 0), (0.5, 0.1))
    assert points[0] == (0.5, 0) and points[-1] == (2, 0) and len(points) == 31
    assert line((0, 0), (0, 3), (-1, -1))[0] == (0, 0)  # behind the start: the whole line
    assert line((0, 0), (0, 3), (0, 9))[-1] == (0, 3)
    assert line((1, 1), (1, 1), (0, 0))[-1] == (1, 1)
    assert abs(wrap(math.radians(350)) + math.radians(10)) < 1e-9
    print('selftest ok')


def main():
    import rclpy
    from action_msgs.msg import GoalStatus
    from ament_index_python.packages import get_package_share_directory
    from geometry_msgs.msg import PoseStamped
    from nav2_msgs.action import FollowPath, Spin
    from rclpy.action import ActionClient
    from rclpy.duration import Duration
    from rclpy.parameter import Parameter
    from rclpy.time import Time
    from tf2_ros import Buffer, TransformException, TransformListener

    rclpy.init()
    node = rclpy.create_node('patrol_route', parameter_overrides=[Parameter('use_sim_time', value=True)])
    log = node.get_logger()
    run, route = (node.declare_parameter(name, '').value for name in ('run', 'route'))
    with open(os.path.join(get_package_share_directory('ros2_car_description'), 'worlds', 'pump_room.yaml')) as f:
        room = yaml.safe_load(f)
    drive = {'speed': 0.3, 'turn_speed': 0.4, 'route': room['loop_route']}
    if run:
        with open(run) as f:
            drive = yaml.safe_load(f)['drive']
    corners = room[route] if route else drive['route']

    tf = Buffer()
    TransformListener(tf, node)
    follow, spin = ActionClient(node, FollowPath, 'follow_path'), ActionClient(node, Spin, 'spin')

    def now():
        return node.get_clock().now().nanoseconds * 1e-9

    def own_place():
        """x, y, yaw on the map, as AMCL and the wheels say."""
        end = time.monotonic() + READY
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
            try:
                p = tf.lookup_transform('map', 'base_link', Time()).transform
            except TransformException:
                continue
            q = p.rotation
            return p.translation.x, p.translation.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        raise SystemExit('FAIL  the robot does not know where it is on the map')

    def do(client, goal, limit, what):
        """Send a goal to Nav2 and wait for its end, at most `limit` simulated seconds. True when it is reached."""
        end = time.monotonic() + READY
        while True:  # a Nav2 node that is still waking up refuses goals
            handle = None
            if client.wait_for_server(timeout_sec=1.0):
                sent = client.send_goal_async(goal)
                rclpy.spin_until_future_complete(node, sent, timeout_sec=10)
                handle = sent.result()
            if handle and handle.accepted:
                break
            if time.monotonic() > end:
                raise SystemExit(f'FAIL  Nav2 does not take the goal: {what}')
            time.sleep(0.5)
        ended, late = handle.get_result_async(), now() + limit
        while not ended.done():
            rclpy.spin_once(node, timeout_sec=0.1)
            if now() > late:
                rclpy.spin_until_future_complete(node, handle.cancel_goal_async(), timeout_sec=10)
                log.warning(f'{what}: not done after {limit:.0f} s')
                return False
        if ended.result().status == GoalStatus.STATUS_SUCCEEDED:
            return True
        log.warning(f'{what}: Nav2 gave up, error {ended.result().result.error_code}')
        return False

    def follow_line(start, end):
        points, goal = line(start, end, own_place()[:2]), FollowPath.Goal(controller_id='FollowPath')
        goal.path.header.frame_id = 'map'
        goal.path.header.stamp = node.get_clock().now().to_msg()
        heading = math.atan2(end[1] - start[1], end[0] - start[0])
        for x, y in points:
            p = PoseStamped(header=goal.path.header)
            p.pose.position.x, p.pose.position.y = float(x), float(y)
            p.pose.orientation.z, p.pose.orientation.w = math.sin(heading / 2), math.cos(heading / 2)
            goal.path.poses.append(p)
        return do(follow, goal, 2 * math.dist(points[0], end) / drive['speed'] + 20, f'line to {end}')

    def turn(angle, what):
        limit = 2 * abs(angle) / drive['turn_speed'] + 10
        return do(spin, Spin.Goal(target_yaw=angle, time_allowance=Duration(seconds=limit).to_msg()), limit + 5, what)

    def must(job, what):
        for _ in range(TRIES):
            if job():
                return
        raise SystemExit(f'FAIL  {what}: given up after {TRIES} tries')

    def face(to):
        x, y, yaw = own_place()
        angle = wrap(math.atan2(to[1] - y, to[0] - x) - yaw)
        # Smaller than this the controller corrects by itself while driving.
        return abs(angle) < 0.05 or turn(angle, f'turn towards {to}')

    began, here = now(), own_place()[:2]
    for i, corner in enumerate(corners):
        there = corner['x'], corner['y']
        must(lambda: face(there), f'turn towards corner {i + 1}')
        must(lambda: follow_line(here, there), f'line to corner {i + 1}')
        x, y, _ = own_place()
        log.info(f'corner {i + 1}/{len(corners)} {there} reached, {math.dist((x, y), there) * 100:.0f} cm beside it (own idea)')
        if corner.get('spin'):
            must(lambda: turn(2 * math.pi, f'full turn at corner {i + 1}'), f'full turn at corner {i + 1}')
        here = there
    log.info(f'route done after {now() - began:.0f} simulated seconds')
    rclpy.shutdown()


if __name__ == '__main__':
    selftest() if '--selftest' in sys.argv else main()
