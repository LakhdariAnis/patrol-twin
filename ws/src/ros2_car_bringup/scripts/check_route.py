#!/usr/bin/env python3
"""Checks that the patrol route of the pump room is free: nothing stands closer than 0.9 m to its line.

  ros2 run ros2_car_bringup check_route.py [metres]   default 0.9; exit code 1 when something is too close

It looks at the world file, not at the running simulation: every shape to bump into, and every plain visible
box or cylinder, between 2 cm and 1.2 m above the floor (the robot is 0.7 m tall). The route and the walls come
from worlds/pump_room.yaml, and the zones there must fill the room. Visible downloaded shapes count only through their collision shape.
"""
import itertools
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

LOWEST, HIGHEST = 0.02, 1.2  # m; stains and the floor are lower, pipes and lamps above the robot are higher
STEP = 0.02  # m between the points of the route that are checked


def matrix(pose):
    """4 x 4 matrix of an SDF <pose> element. None means no pose."""
    m = np.eye(4)
    if pose is None:
        return m
    x, y, z, *turn = (float(v) for v in pose.text.split())
    if pose.get('degrees') == 'true':
        turn = [math.radians(a) for a in turn]
    (sr, cr), (sp, cp), (sy, cy) = ((math.sin(a), math.cos(a)) for a in turn)
    m[:3, :3] = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) \
        @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    m[:3, 3] = x, y, z
    return m


def corners(shape):
    """The corners of the box around a <box>, <cylinder> or <sphere>, or None for another shape."""
    if shape.tag == 'box':
        size = [float(v) for v in shape.findtext('size').split()]
    elif shape.tag in ('cylinder', 'sphere'):
        wide = 2 * float(shape.findtext('radius'))
        size = [wide, wide, float(shape.findtext('length', str(wide)))]
    else:
        return None
    return np.array([[s * v / 2 for s, v in zip(size, signs)] for signs in itertools.product((-1, 1), repeat=3)])


def shapes(world, models):
    """(name, corners in the world) of every shape in the world, also of the included models."""
    for item in world:
        if item.tag == 'include':
            name = item.findtext('uri').split('/')[-1]
            model = ET.parse(os.path.join(models, name, 'model.sdf')).getroot().find('model')
            label = item.findtext('name', name)
        elif item.tag == 'model':
            model, label = item, item.get('name')
        else:
            continue
        place = matrix(item.find('pose'))
        for link in model.iter('link'):
            for part in (*link.iter('collision'), *link.iter('visual')):
                points = corners(part.find('geometry')[0])
                if points is not None:
                    turn = place @ matrix(link.find('pose')) @ matrix(part.find('pose'))
                    yield f'{label} ({part.get("name")})', points @ turn[:3, :3].T + turn[:3, 3]


def distance(point, points):
    """From a place on the floor to the shape seen from above. 0 inside it."""
    hull = []  # the outline of the points, counter-clockwise (Andrew's monotone chain)
    points = sorted({(round(x, 6), round(y, 6)) for x, y, _ in points})
    for row in (points, points[::-1]):
        half = []
        for p in row:
            while len(half) > 1 and np.cross(np.subtract(half[-1], half[-2]), np.subtract(p, half[-1])) <= 0:
                half.pop()
            half.append(p)
        hull += half[:-1]
    a, b, p = np.array(hull), np.roll(hull, -1, axis=0), np.asarray(point, float)
    edge, to = b - a, p - a
    if np.all(edge[:, 0] * to[:, 1] - edge[:, 1] * to[:, 0] >= 0):
        return 0.0
    along = np.clip((to * edge).sum(1) / (edge ** 2).sum(1), 0, 1)
    return float(np.hypot(*(to - along[:, None] * edge).T).min())


def route_points(places):
    ends = [(p['x'], p['y']) for p in places]
    for a, b in zip(ends[-1:] + ends[:-1], ends):  # the patrol is a closed loop
        for t in np.linspace(0, 1, max(2, int(math.dist(a, b) / STEP) + 1)):
            yield np.add(a, np.multiply(t, np.subtract(b, a)))


def check_zones(facts):
    """The quiet and noisy zones must cover the whole room, without overlap."""
    room, zones = facts['room'], facts['zones']
    xs, ys = (np.arange(room[f'{a}_min'] + 0.05, room[f'{a}_max'], 0.1) for a in 'xy')
    for x, y in itertools.product(xs, ys):
        inside = [z['name'] for z in zones if z['x_min'] < x < z['x_max'] and z['y_min'] < y < z['y_max']]
        assert len(inside) == 1, f'({x:.2f}, {y:.2f}) lies in {len(inside)} zones: {inside}'


def selftest():
    box = ET.fromstring('<box><size>2 1 1</size></box>')
    turned = matrix(ET.fromstring('<pose degrees="true">5 0 0 0 0 90</pose>'))
    points = corners(box) @ turned[:3, :3].T + turned[:3, 3]
    assert abs(distance((0, 0), points) - 4.5) < 1e-6  # turned a quarter: 1 m wide along x
    assert abs(distance((4.5 - 3, 1 + 4), points) - 5) < 1e-6  # from its corner: 3-4-5 triangle
    assert distance((5.2, 0.3), points) == 0
    loop = [{'x': 0, 'y': 0}, {'x': 2, 'y': 0}, {'x': 2, 'y': 2}]
    assert min(math.dist(p, (1, 1)) for p in route_points(loop)) < 0.02  # the way back to the start counts


def main(limit):
    import xacro
    import yaml
    from ament_index_python.packages import get_package_share_directory
    share = get_package_share_directory('ros2_car_description')
    with open(f'{share}/worlds/pump_room.yaml') as f:
        facts = yaml.safe_load(f)
    check_zones(facts)
    route = list(route_points(facts['loop_route']))
    world = ET.fromstring(xacro.process_file(f'{share}/worlds/pump_room.sdf').toxml()).find('world')

    found = {}
    for name, points in shapes(world, f'{share}/models'):
        if points[:, 2].max() > LOWEST and points[:, 2].min() < HIGHEST:
            found[name] = min(distance(p, points) for p in route[::5])
            if found[name] < limit + 5 * STEP:  # close: look at every point
                found[name] = min(distance(p, points) for p in route)
    assert found, 'no shapes found in the world'
    nearest = sorted(found.items(), key=lambda item: item[1])
    for name, metres in nearest[:8]:
        print(f'{"FAIL" if metres < limit else "ok  "}  {metres:.2f} m  {name}')
    bad = sum(metres < limit for metres in found.values())
    print(f'{len(found)} shapes at robot height, {bad} closer than {limit} m to the patrol route')
    return 1 if bad else 0


if __name__ == '__main__':
    selftest()
    sys.exit(main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.9))
