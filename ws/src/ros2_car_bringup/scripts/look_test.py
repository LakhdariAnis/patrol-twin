#!/usr/bin/env python3
"""Lamps and pictures for the test world test_look.sdf. Started by scripts/test_look.sh.

  look_test.py world <setting> <in.sdf> <out.sdf>   write the world with these lamps
  look_test.py shots <world name> <folder> [<name>:<x>,<y>,<yaw> ...]
                                                    move the robot to each spot, save colour and depth.
                                                    FIXED=1: for a world without gravity (sim.launch.py gravity:=false)
  look_test.py turn                                 turn on the spot, to measure a recording
"""
import math
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

# Lamp places in the room (x, y); two rows, as in the photo.
PLACES = {4: [(x, y) for x in (0.8, 6.8) for y in (0.5, 5.5)],
          6: [(x, y) for x in (-0.2, 3.8, 7.8) for y in (0.5, 5.5)]}
# lamps, lights along each lamp, do the lamps make shadows, sun
SETTINGS = {'4_none': (4, 1, False, True), '4_hard': (4, 1, True, True), '4_soft': (4, 3, True, True),
            '6_none': (6, 1, False, True), '6_hard': (6, 1, True, True), '6_soft': (6, 3, True, True),
            '4_hard_nosun': (4, 1, True, False), 'sun_only': (0, 1, False, True)}
LAMP_Z, LAMP_LENGTH, TOTAL = 3.3, 1.2, 3.6  # m, m, brightness of all lamps together
# Robot spots: x, y, yaw in degrees. The puddles are at y = 4.6, the wall at y = 8.
SPOTS = {'near': (3.9, 1.9, 90), 'far': (3.9, -1.0, 90), 'room': (-1.2, -0.6, 42),
         'walls': (3.8, 5.3, 90)}


def lights(setting):
    """The lamp bodies, their lights and the sun as SDF elements."""
    count, parts, shadows, sun = SETTINGS[setting]
    found = []
    for i, (x, y) in enumerate(PLACES.get(count, [])):
        found.append(f'''<model name="lamp_{i}"><static>true</static><pose>{x} {y} {LAMP_Z + 0.06} 0 0 0</pose>
          <link name="link"><visual name="visual"><cast_shadows>false</cast_shadows>
          <geometry><box><size>{LAMP_LENGTH} 0.15 0.08</size></box></geometry>
          <material><diffuse>1 1 1 1</diffuse><emissive>1 0.98 0.92 1</emissive></material></visual></link></model>''')
        for k in range(parts):
            dx = 0 if parts == 1 else LAMP_LENGTH * (k / (parts - 1) - 0.5)
            found.append(f'''<light type="point" name="lamp_{i}_{k}"><pose>{x + dx} {y} {LAMP_Z} 0 0 0</pose>
              <cast_shadows>{str(shadows).lower()}</cast_shadows><intensity>{TOTAL / count / parts}</intensity>
              <diffuse>1 0.98 0.92 1</diffuse><specular>0.6 0.6 0.55 1</specular>
              <attenuation><range>14</range><constant>0.4</constant><linear>0.1</linear>
              <quadratic>0.05</quadratic></attenuation></light>''')
    if sun:
        found.append('''<light type="directional" name="sun"><pose>12 3 6 0 0 0</pose>
          <cast_shadows>true</cast_shadows><intensity>3</intensity><direction>-0.8 0.15 -0.5</direction>
          <diffuse>1 0.95 0.85 1</diffuse><specular>0.5 0.5 0.5 1</specular></light>''')
    return [ET.fromstring(text) for text in found]


def write_world(setting, source, target):
    tree = ET.parse(source)
    world = tree.find('world')
    world.set('name', os.path.basename(target).removesuffix('.sdf'))
    for old in [e for e in world if e.tag == 'light' or e.get('name', '').startswith('lamp_')]:
        world.remove(old)
    world.extend(lights(setting))
    for i, x in enumerate((2.6, 5.0)):  # something that makes a shadow
        world.append(ET.fromstring(f'<include><uri>model://ros2_car_description/models/pump</uri>'
                                   f'<name>pump_{i}</name><pose>{x} 6.6 0 0 0 0.4</pose></include>'))
    tree.write(target)


def shots(world, folder, *spots):
    import cv2
    import numpy as np
    import rclpy
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image

    os.makedirs(folder, exist_ok=True)
    rclpy.init()
    node = rclpy.create_node('look_test')
    last = {}
    node.create_subscription(Image, '/camera/image_raw', lambda m: last.update(rgb=m), 10)
    node.create_subscription(Image, '/camera/depth/image_raw', lambda m: last.update(depth=m), 10)
    node.create_subscription(Odometry, '/ground_truth', lambda m: last.update(truth=m), 10)

    def wait(simulated, limit=60):
        """Let the pictures run on for some simulated seconds. False when none come."""
        first, end = None, time.monotonic() + limit
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.2)
            if 'rgb' in last and 'depth' in last:
                now = last['rgb'].header.stamp.sec + last['rgb'].header.stamp.nanosec * 1e-9
                first = now if first is None else first
                if now - first >= simulated:
                    return True
        return False

    fixed = bool(os.environ.get('FIXED'))
    z = 0.06 if fixed else 0.065  # without gravity the robot hangs 1 mm above the floor

    def seconds(m):
        return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    def wait_there(x, y, half, limit=200):
        """Until colour and depth of one moment come, 0.1 s after Gazebo says that the robot is there. False when not."""
        since, end = None, time.monotonic() + limit
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.2)
            if since is None and 'truth' in last:
                p, q = last['truth'].pose.pose.position, last['truth'].pose.pose.orientation
                if max(abs(p.x - x), abs(p.y - y)) < 1e-4 and abs(q.z * math.cos(half) - q.w * math.sin(half)) < 1e-4:
                    since = seconds(last['truth'])
            elif since is not None and 'rgb' in last and 'depth' in last:
                if seconds(last['rgb']) == seconds(last['depth']) >= since + 0.1:
                    return True
        return False

    if not wait(2, limit=300):  # a busy laptop starts slowly
        print('FAIL  no pictures from the robot')
        return 1
    wanted = {name: [float(v) for v in place.split(',')] for name, place in (s.split(':') for s in spots)} or SPOTS
    for name, (x, y, yaw) in wanted.items():
        half = math.radians(yaw) / 2
        request = (f'name: "ros2_car", position: {{x: {x}, y: {y}, z: {z}}}, '
                   f'orientation: {{z: {math.sin(half)}, w: {math.cos(half)}}}')
        for _ in range(3):  # Gazebo's answer gets lost now and then; the same place again does no harm
            done = subprocess.run(['gz', 'service', '-s', f'/world/{world}/set_pose', '--reqtype', 'gz.msgs.Pose',
                                   '--reptype', 'gz.msgs.Boolean', '--timeout', '5000', '--req', request],
                                  capture_output=True, text=True)
            if 'data: true' in done.stdout:
                break
        if 'data: true' not in done.stdout:
            print(f'FAIL  could not move the robot to {name}: {done.stdout} {done.stderr}')
            return 1
        last.clear()
        if not (wait_there(x, y, half) if fixed else wait(1.5)):
            print(f'FAIL  no picture at {name}')
            return 1
        rgb, depth = last['rgb'], last['depth']
        picture = np.frombuffer(rgb.data, np.uint8).reshape(rgb.height, rgb.width, 3)
        cv2.imwrite(f'{folder}/{name}.png', picture[:, :, ::-1])
        np.save(f'{folder}/{name}_depth.npy', np.frombuffer(depth.data, np.float32).reshape(depth.height, depth.width))
        print(f'{name}: average brightness {picture.mean():.0f} of 255, '
              f'too bright {100 * (picture.min(axis=2) >= 254).mean():.1f} %')
    return 0


def turn():
    import rclpy
    from geometry_msgs.msg import Twist
    rclpy.init()
    node = rclpy.create_node('look_turn')
    pub = node.create_publisher(Twist, '/cmd_vel', 10)
    msg = Twist()
    msg.angular.z = 0.6
    while True:  # test_look.sh stops it
        pub.publish(msg)
        time.sleep(0.05)


if __name__ == '__main__':
    job, *args = sys.argv[1:]
    sys.exit({'world': write_world, 'shots': shots, 'turn': turn}[job](*args))
