#!/usr/bin/env python3
"""Checks that the patrol route of the pump room is free: nothing stands too close to its line.

  ros2 run ros2_car_bringup check_route.py              the frozen room and its route: at least 0.9 m
  ros2 run ros2_car_bringup check_route.py <run file>   the world and the route of that run: at least 0.8 m

Exit code 1 when something is too close. --limit <metres> asks for another distance.
It looks at the world file, not at the running simulation: every shape to bump into, and every plain visible
box or cylinder, between 2 cm and 1.2 m above the floor (the robot is 0.7 m tall). The route and the walls come
from worlds/pump_room.yaml, and the zones there must fill the room. Visible downloaded shapes count only through their collision shape.
A puddle is flat, so it may lie closer: at least 0.55 m, so that the robot does not drive through it.
"""
import argparse
import itertools
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

LOWEST, HIGHEST = 0.02, 1.2  # m; stains and the floor are lower, pipes and lamps above the robot are higher
STEP = 0.02  # m between the points of the route that are checked
# Metres. A corner of a run moves up to 0.1 m, and the nearest thing is at 0.93 m from the normal route.
# 0.8 m is the robot's circle of 0.42 m, and the rest is for driving errors.
NORMAL_LIMIT, RUN_LIMIT = 0.9, 0.8
PUDDLE_LIMIT = 0.55  # the same circle and the largest measured driving error, 9 cm, and a little more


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


def distance(places, points):
    """From the nearest of the places on the floor to the shape seen from above. 0 inside it."""
    hull = []  # the outline of the points, counter-clockwise (Andrew's monotone chain)
    points = sorted({(round(x, 6), round(y, 6)) for x, y, _ in points})
    for row in (points, points[::-1]):
        half = []
        for p in row:
            while len(half) > 1 and ((half[-1][0] - half[-2][0]) * (p[1] - half[-1][1])
                                     - (half[-1][1] - half[-2][1]) * (p[0] - half[-1][0])) <= 0:
                half.pop()
            half.append(p)
        hull += half[:-1]
    a, b, p = np.array(hull), np.roll(hull, -1, axis=0), np.asarray(places, float)[:, None]
    edge, to = b - a, p - a  # to: from every corner of the outline to every place
    if np.any(np.all(edge[:, 0] * to[..., 1] - edge[:, 1] * to[..., 0] >= 0, axis=1)):
        return 0.0
    along = np.clip((to * edge).sum(-1) / (edge ** 2).sum(-1), 0, 1)
    return float(np.linalg.norm(to - along[..., None] * edge, axis=-1).min())


def route_points(places, start=None):
    """Points every 2 cm along the patrol, a closed loop, and from where the robot starts to its first corner."""
    ends = [(p['x'], p['y']) for p in places]
    lines = list(zip(ends[-1:] + ends[:-1], ends))
    if start:
        lines.append(((start['x'], start['y']), ends[0]))
    return np.concatenate([np.linspace(a, b, max(2, int(math.dist(a, b) / STEP) + 1)) for a, b in lines])


def nearest(world, models, route):
    """(metres, name) of every shape at robot height, the nearest first. route: points on the floor."""
    found = {}
    for name, points in shapes(world, models):
        if points[:, 2].max() > LOWEST and points[:, 2].min() < HIGHEST:
            found[name] = min(distance(route, points), found.get(name, math.inf))
    assert found, 'no shapes found in the world'
    return sorted((metres, name) for name, metres in found.items())


def nearest_puddles(world, route):
    """(metres, name) of every puddle: the only flat shapes drawn with an outline (<polyline>)."""
    found = []
    for model in world.iterfind('model'):
        x, y = matrix(model.find('pose'))[:2, 3]
        for outline in model.iter('polyline'):
            points = [[float(v) for v in p.text.split()] for p in outline.iterfind('point')]
            found.append((distance(route, [(x + a, y + b, 0) for a, b in points]), model.get('name')))
    return sorted(found)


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
    assert abs(distance([(0, 0)], points) - 4.5) < 1e-6  # turned a quarter: 1 m wide along x
    assert abs(distance([(-9, 0), (4.5 - 3, 1 + 4)], points) - 5) < 1e-6  # from its corner: 3-4-5 triangle
    assert distance([(-9, 0), (5.2, 0.3)], points) == 0
    loop = [{'x': 0, 'y': 0}, {'x': 2, 'y': 0}, {'x': 2, 'y': 2}]
    assert min(math.dist(p, (1, 1)) for p in route_points(loop)) < 0.02  # the way back to the start counts
    assert min(math.dist(p, (0, 1)) for p in route_points(loop, {'x': 0, 'y': 2})) < 0.02  # and the way to corner 1
    oil = ET.fromstring('<world><model name="oil"><pose>5 1 0 0 0 0</pose><polyline><point>-1 -1</point><point>1 -1</point>'
                        '<point>0 1</point></polyline></model></world>')
    (metres, name), = nearest_puddles(oil, [(1, 0)])
    assert name == 'oil' and abs(metres - 3) < 1e-6


def main():
    import yaml
    from ament_index_python.packages import get_package_share_directory
    from run_world import load
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', nargs='?', default='', help='run file of make_run.py; without it the frozen room')
    parser.add_argument('--limit', type=float, help='metres')
    args = parser.parse_args()
    share = get_package_share_directory('ros2_car_description')
    with open(f'{share}/worlds/pump_room.yaml') as f:
        facts = yaml.safe_load(f)
    check_zones(facts)
    corners = facts['loop_route']
    if args.run:
        with open(args.run) as f:
            corners = yaml.safe_load(f)['drive']['route']
    limit = args.limit or (NORMAL_LIMIT if corners == facts['loop_route'] else RUN_LIMIT)
    world, route = load(f'{share}/worlds/pump_room.sdf', args.run).find('world'), route_points(corners, facts['robot_start'])
    found, puddles = nearest(world, f'{share}/models', route), nearest_puddles(world, route)
    for metres, name, least in (*((*f, limit) for f in found[:8]), *((*f, PUDDLE_LIMIT) for f in puddles)):
        print(f'{"FAIL" if metres < least else "ok  "}  {metres:.3f} m  {name}')
    bad = sum(metres < limit for metres, _ in found)
    wet = sum(metres < PUDDLE_LIMIT for metres, _ in puddles)
    print(f'{len(found)} shapes at robot height, {bad} closer than {limit} m to the patrol route; '
          f'{len(puddles)} puddles, {wet} closer than {PUDDLE_LIMIT} m')
    return 1 if bad or wet else 0


if __name__ == '__main__':
    selftest()
    sys.exit(main())
