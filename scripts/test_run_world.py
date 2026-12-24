"""Second half of `make_run.py --selftest`: puts run files into the world file, without starting Gazebo."""
import copy
import json
import pathlib
import struct
import sys
import tempfile
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import yaml
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'ws/src/ros2_car_bringup/scripts'))
from check_route import RUN_LIMIT, matrix, nearest, route_points, shapes  # noqa: E402
from run_world import CART, TOOLS, change, load  # noqa: E402
from test_models import BUILDING  # noqa: E402

BUILDING = BUILDING - {'factory', 'water_tower'}  # outside

PACKAGE = ROOT / 'ws/src/ros2_car_description'
WORLD = str(PACKAGE / 'worlds/pump_room.sdf')
LOOSE = ('bucket', 'broom', 'hose', CART, *TOOLS)
TOUCH = 1e-4  # m2, less overlap than this is only touching


def mesh_triangles(model):
    """(points, corner numbers of each triangle) of every part of the model's mesh, in the model's own axes."""
    folder, parts = PACKAGE / 'models' / model, []
    for visual in ET.parse(folder / 'model.sdf').getroot().iterfind('.//visual'):
        mesh, place = visual.find('geometry/mesh'), matrix(visual.find('pose'))
        if mesh is None:
            continue
        uri, wanted = mesh.findtext('uri'), mesh.findtext('submesh/name')
        scale = [float(v) for v in mesh.findtext('scale', '1 1 1').split()]
        data = (PACKAGE.parent / uri[8:] if uri.startswith('model://') else folder / uri).read_bytes()
        size = struct.unpack('<I', data[12:16])[0]
        g, binary = json.loads(data[20:20 + size]), data[28 + size:]

        def values(accessor, kind, wide):
            a = g['accessors'][accessor]
            view = g['bufferViews'][a['bufferView']]
            assert view.get('byteStride', wide * kind().itemsize) == wide * kind().itemsize, 'mixed data is not supported'
            start = view.get('byteOffset', 0) + a.get('byteOffset', 0)
            return np.frombuffer(binary, kind, a['count'] * wide, start).reshape(-1, wide)

        for node in g['nodes']:
            if 'mesh' not in node or (wanted and node.get('name') != wanted):
                continue
            assert not {'rotation', 'matrix', 'children'} & node.keys(), f'{model}: turned parts are not supported'
            for part in g['meshes'][node['mesh']]['primitives']:
                points = values(part['attributes']['POSITION'], np.float32, 3) * node.get('scale', [1, 1, 1]) + node.get('translation', [0, 0, 0])
                kind = {5123: np.uint16, 5125: np.uint32}[g['accessors'][part['indices']]['componentType']]
                parts.append(((points * scale) @ place[:3, :3].T + place[:3, 3], values(part['indices'], kind, 1).reshape(-1, 3)))
    assert parts, f'no mesh of {model}'
    return parts


def mesh_pieces(model):
    """The points of every loose piece of the model's mesh (one pipe, one clamp), in the model's own axes."""
    pieces = []
    for points, corners in mesh_triangles(model):
        points, same = np.unique(points.round(3), axis=0, return_inverse=True)  # to the millimetre
        a, b, c = same.reshape(-1)[corners].T
        links = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, c])), shape=(len(points),) * 2)
        piece = connected_components(links, directed=False)[1]
        order = np.argsort(piece, kind='stable')
        pieces += np.split(points[order], np.flatnonzero(np.diff(piece[order])) + 1)
    return pieces


def outline(points):
    return cv2.convexHull(points[:, :2].astype(np.float32))


def loose_shapes(world, meshes):
    found = {}
    for item in world.iter('include'):
        name = item.findtext('name')
        if name in LOOSE:
            model = item.findtext('uri').split('/')[-1]
            if model not in meshes:
                meshes[model] = np.concatenate(mesh_pieces(model))
            turn = matrix(item.find('pose'))
            found[name] = meshes[model] @ turn[:3, :3].T + turn[:3, 3]
    assert set(found) == set(LOOSE)
    return found


def flat(name, points):
    """Name, lowest and highest point, and the outline seen from above."""
    return name, points[:, 2].min(), points[:, 2].max(), outline(points)


def overlaps(loose, others):
    """Pairs of things that stand in each other: seen from above, and at the same height."""
    found = {}
    for name, low, high, mine in loose:
        for other, its_low, its_high, its in [*others, *loose]:
            if other != name and its_low < high - 0.005 and its_high > low + 0.005:
                area = cv2.intersectConvexConvex(mine, its)[0]
                if area > TOUCH:
                    found[name, other] = area
    return found


def test_world(config):
    from make_run import KINDS, make_run, text
    facts = yaml.safe_load((PACKAGE / 'worlds/pump_room.yaml').read_text())['room']
    room = load(WORLD)
    frozen, world = ET.tostring(room.getroot()), room.find('world')
    # One box around joined pipes is far too big: for them every pipe counts by itself.
    skip = {*LOOSE, *BUILDING}
    fixed = [flat(n, p) for n, p in shapes(world, str(PACKAGE / 'models')) if n.split(' (')[0] not in skip]
    for item in world.iter('include'):
        model, turn = item.findtext('uri').split('/')[-1], matrix(item.find('pose'))
        if model in BUILDING:
            fixed += [flat(item.findtext('name'), p @ turn[:3, :3].T + turn[:3, 3]) for p in mesh_pieces(model)]
    meshes = {}
    normal = overlaps([flat(*item) for item in loose_shapes(world, meshes).items()], fixed)

    def world_of(run):
        tree = copy.deepcopy(room)
        change(tree.find('world'), run)
        return tree

    with tempfile.NamedTemporaryFile('w', suffix='.yaml') as f:  # the way of sim.launch.py, with a file
        run = make_run(7, 'test', config)
        f.write(text(run))
        f.flush()
        assert ET.tostring(load(WORLD, f.name).getroot()) == ET.tostring(world_of(run).getroot()) != frozen

    for kind in KINDS:
        assert ET.tostring(world_of(make_run(0, kind, config)).getroot()) == frozen, f'seed 0, {kind}: not the frozen room'
    assert ET.tostring(world_of(make_run(7, 'map', config)).getroot()) == frozen, 'map: not the frozen room'

    # The route check must see an added thing, a moved thing and a moved corner. pick_seeds() must then take another seed.
    def closest(run, added=''):
        world = world_of(run).find('world')
        world.extend([ET.fromstring(added)] if added else [])
        return nearest(world, str(PACKAGE / 'models'), route_points(run['drive']['route']))[0]
    run = make_run(7, 'test', config)
    place = '<include><uri>model://ros2_car_description/models/toolbox</uri><name>lost</name><pose>3.5 {} 0 0 0 0</pose></include>'
    assert closest(run)[0] >= RUN_LIMIT
    for y, least, most in ((0, 0, 0), (0.7, 0.3, RUN_LIMIT)):
        metres, name = closest(run, place.format(y))
        assert name.startswith('lost') and least <= metres <= most, (metres, name)
    cart, corner = copy.deepcopy(run), copy.deepcopy(run)
    cart['things'][CART]['y'] = 0.6
    corner['drive']['route'][1]['y'] += 0.5
    assert closest(cart)[1].startswith(CART) and max(closest(cart)[0], closest(corner)[0]) < RUN_LIMIT

    from make_run_list import pick_seeds
    blocked = 4
    found = pick_seeds(config, lambda run: (0.5 if run['seed'] == blocked else 1, 'lost', RUN_LIMIT))
    assert blocked in found['thrown_away'][f'lost closer than {RUN_LIMIT} m to its route']
    assert blocked not in {run['seed'] for run in found['runs']}
    print('ok    the route check sees an added thing, a moved thing and a moved corner; a seed that fails is thrown away')

    problems = {}
    seeds = range(1, 301)
    for seed in seeds:
        run = make_run(seed, 'test', config)
        tree = world_of(run)
        world = tree.find('world')
        off, shining = run['light']['lamp_off'], 0
        for light in world.iter('light'):
            shining += light.get('name').startswith('lamp_') and float(light.findtext('intensity')) > 0
        assert shining == (18 if off is None else 15), f'seed {seed}: {shining} lights shine'
        loose = loose_shapes(world, meshes)
        for name, points in loose.items():
            low, high = points.min(axis=0), points.max(axis=0)
            out = max(facts['x_min'] - low[0], high[0] - facts['x_max'], facts['y_min'] - low[1], high[1] - facts['y_max'], -0.01 - low[2])
            if out > 0:
                problems[name, 'the wall or floor'] = max(out, problems.get((name, 'the wall or floor'), 0))
        loose = [flat(*item) for item in loose.items()]
        for pair, area in overlaps(loose, fixed).items():
            if area > normal.get(pair, 0) + TOUCH:
                problems[pair] = max(area, problems.get(pair, 0))
        for mark in run['marks']:
            circle = np.array([[mark['x'] + mark['size'] / 2 * np.cos(a), mark['y'] + mark['size'] / 2 * np.sin(a)]
                               for a in np.linspace(0, 2 * np.pi, 24)], np.float32)
            for name, low, high, its in [*fixed, *loose]:
                if high > 0.01 and low < 0.3 and cv2.intersectConvexConvex(circle, its)[0] > TOUCH:
                    problems['mark', name] = (mark['x'], mark['y'])
    assert not problems, f'things stand in each other: {problems}'
    print(f'ok    {len(seeds)} worlds: loose things inside the room and not in each other, marks on free floor; '
          'seed 0 and `map` give the frozen room')
