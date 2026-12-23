#!/usr/bin/env python3
"""Puts all models in the test room and takes pictures with their names. Started by scripts/show_models.sh.

  show_models.py world <models folder> <in.sdf> <out.sdf>   write the room with the models in it
  show_models.py shots <models folder> <world name> <out>   a picture of each group, with the names
"""
import math
import os
import sys
import xml.etree.ElementTree as ET

import look_test

LAMPS = '6_soft'  # the lamps chosen in step 106
FOCAL, WIDTH, HEIGHT = 640 / math.tan(1.396 / 2), 1280, 960  # the robot's camera in high quality
CAMERA_X, CAMERA_Z = 0.24, 0.48  # m, the camera from the robot's middle and from the floor


def pipes(kind):
    return [(2.4, 0.11, [f'pipe_{kind}_{p}' for p in (
                '200cm', '100cm', '60cm', '40cm', '20cm', 'valve_large', 'valve_small_1', 'thin_valve_1', 's_curve_2',
                'turn_long', 'turn_short', 'junction_t', 'junction_x', 'to_thin')]),
            (1.9, 0.1, [f'pipe_{kind}_thin_200cm']),
            (1.6, 0.12, [f'pipe_{kind}_{p}' for p in ('thin_100cm', 'thin_60cm', 'thin_20cm')]),
            (1.3, 0.15, [f'pipe_{kind}_{p}' for p in (
                'thin_turn_short', 'thin_junction_t', 'thin_support', 'support', 'support_long')])]


# group: (robot x, y, heading in degrees, rows); a row: (distance from the camera, gap, models)
GROUPS = {
    'machines_1': (1.7, 2.9, 90, [(4.2, 0.35, ['valve', 'generator', 'pump'])]),
    'machines_2': (1.8, 3.0, -90, [(4.1, 0.3, ['compressor', 'console', 'desk'])]),
    'barrels_boxes': (5.4, 3.0, 0, [(3.7, 0.25, ['barrel_red', 'barrel_blue_plastic', 'barrel_blue_steel', 'propane_tank',
                                                 'utility_box_blue', 'utility_box_green', 'power_box'])]),
    'furniture': (7.2, 3.8, 90, [(3.3, 0.2, ['rack', 'tool_cart', 'tool_chest', 'screen', 'toolbox'])]),
    'tools': (7.2, 1.3, -90, [(2.3, 0.25, ['jerrycan_metal', 'fire_extinguisher', 'wet_floor_sign', 'jerrycan_plastic', 'drill']),
                              (1.8, 0.12, ['crowbar', 'pipe_wrench', 'adjustable_wrench', 'sledgehammer'])]),
    'pipes_metal': (0.9, 1.5, 180, pipes('metal')),
    'pipes_pvc': (0.9, 5.3, 180, pipes('pvc')),
    'flanged': (0.8, 3.2, 0, [(2.6, 0.14, [f'flanged_{p}' for p in (
        'straight_195cm', 'straight_86cm', 'offset', 'elbow', 'uturn', 'tee', 'cross', 'valve')])]),
}
SIDEWAYS = ('generator', 'pump', 'compressor', 'pipe_wrench', 'adjustable_wrench', 'sledgehammer')  # show the long side


def box_of(models, name):
    """Middle and size of the model, from its collision shape."""
    collision = ET.parse(f'{models}/{name}/model.sdf').find('.//collision')
    pose = [float(x) for x in collision.find('pose').text.split()]
    shape = collision.find('geometry')[0]
    if shape.tag == 'box':
        return pose[:3], [float(x) for x in shape.find('size').text.split()]
    size = [2 * float(shape.find('radius').text)] * 3
    size[0 if pose[4] else 1 if pose[3] else 2] = float(shape.find('length').text)
    return pose[:3], size


def places(models, group):
    """For each model of a group: its pose in the world, and its middle, left and top seen from the camera."""
    x, y, heading, rows = GROUPS[group]
    heading = math.radians(heading)
    for distance, gap, names in rows:
        boxes = [box_of(models, n) for n in names]
        widths = [size[1 if n in SIDEWAYS else 0] for n, (_, size) in zip(names, boxes)]
        right = -(sum(widths) + gap * (len(names) - 1)) / 2
        for name, (middle, size), width in zip(names, boxes, widths):
            yaw = heading - math.pi / 2 + (math.pi / 2 if name in SIDEWAYS else 0)  # the front is at -y
            side, ahead = right + width / 2, distance + CAMERA_X
            wx = x + ahead * math.cos(heading) + side * math.sin(heading)
            wy = y + ahead * math.sin(heading) - side * math.cos(heading)
            wx -= middle[0] * math.cos(yaw) - middle[1] * math.sin(yaw)
            wy -= middle[0] * math.sin(yaw) + middle[1] * math.cos(yaw)
            low = middle[2] - size[2] / 2
            yield name, (wx, wy, -low, yaw), (side, distance, size[2])
            right += width + gap


def write_world(models, source, target):
    look_test.write_world(LAMPS, source, target)
    tree = ET.parse(target)
    world = tree.find('world')
    for old in [m for m in world.findall('model') if m.get('name').startswith('puddle')]:
        world.remove(old)
    for old in world.findall('include'):  # the pumps of the lamp test
        world.remove(old)
    shown = set()
    for group in GROUPS:
        for name, (x, y, z, yaw), _ in places(models, group):
            shown.add(name)
            world.append(ET.fromstring(f'<include><uri>model://ros2_car_description/models/{name}</uri>'
                                       f'<name>{name}</name><pose>{x:.4f} {y:.4f} {z:.4f} 0 0 {yaw:.6f}</pose></include>'))
    if missing := set(os.listdir(models)) - shown:
        sys.exit(f'Not in any picture: {sorted(missing)}')
    tree.write(target)
    print(f'{len(shown)} models in the room')


def shots(models, world, folder):
    import cv2
    look_test.SPOTS = {group: (x, y, heading) for group, (x, y, heading, _) in GROUPS.items()}
    if look_test.shots(world, folder):
        return 1
    font = cv2.FONT_HERSHEY_SIMPLEX
    for group in GROUPS:
        picture = cv2.imread(f'{folder}/{group}.png')
        used = []
        # Names go above their model, moved up until they are free of the others.
        for name, _, (side, distance, top) in places(models, group):
            px = int(WIDTH / 2 + FOCAL * side / distance)
            py = int(HEIGHT / 2 + FOCAL * (CAMERA_Z - top) / distance)
            text = name.removeprefix('pipe_metal_').removeprefix('pipe_pvc_')
            (w, h), _ = cv2.getTextSize(text, font, 0.6, 2)
            left, base = min(max(px - w // 2, 4), WIDTH - w - 4), max(py - 10, h + 8)
            while any(left < l + ow + 8 and l < left + w + 8 and abs(base - b) < h + 10 for l, b, ow in used):
                base -= 4
            used.append((left, base, w))
            cv2.line(picture, (px, py), (px, base), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.rectangle(picture, (left - 4, base - h - 4), (left + w + 4, base + 5), (30, 30, 30), -1)
            cv2.putText(picture, text, (left, base), font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(f'{folder}/{group}_names.jpg', picture)
    return 0


if __name__ == '__main__':
    job, *args = sys.argv[1:]
    sys.exit({'world': write_world, 'shots': shots}[job](*args))
