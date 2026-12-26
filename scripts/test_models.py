#!/usr/bin/env python3
"""Checks every Gazebo model in the repository: python3 scripts/test_models.py

Each needs a config, one box or cylinder as collision shape that fits around the visible mesh, a
longest side between 0.05 m and 4 m (20 m for parts of the building), and a line in CREDITS.md. The size is measured in the mesh file.
"""
import fnmatch
import json
import pathlib
import re
import struct
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
PACKAGE = ROOT / 'ws/src/ros2_car_description'
SMALLEST, LARGEST = 0.05, 4.0  # m, longest side
BUILDING = {'ceiling_pipes', 'duct', 'duct_outlets', 'factory', 'water_tower', 'pump_row_outlet', 'pump_row_inlet', 'pump_row_big_pipe',
            'pump_row_hangers', 'pump_row_posts', 'wall_cables', 'island_pipes', 'island_north', 'island_south', 'island_hangers', 'island_fittings',
            'tank_parts', 'tank_small_pipes', 'panel_parts',
            'wall_pipe_west', 'wall_pipe_west_white', 'wall_pipe_south', 'wall_pipe_south_white', 'wall_pipe_east', 'wall_pipe_east_white'}
SLACK = 0.02  # m, how far the collision shape may differ from the mesh


def glb_json(path):
    data = path.read_bytes()
    return json.loads(data[20:20 + struct.unpack('<I', data[12:16])[0]])


def glb_corners(path, piece):
    """Low and high corners of the parts, in the file's own axes (Gazebo does not turn them)."""
    g = glb_json(path)
    for node in g['nodes']:
        if 'mesh' not in node or (piece and node.get('name') != piece):
            continue
        assert not {'rotation', 'matrix', 'children'} & node.keys(), f'{path.name}: turned parts are not supported'
        scale, move = node.get('scale', [1, 1, 1]), node.get('translation', [0, 0, 0])
        for part in g['meshes'][node['mesh']]['primitives']:
            a = g['accessors'][part['attributes']['POSITION']]
            for corner in (a['min'], a['max']):
                yield [corner[i] * scale[i] + move[i] for i in range(3)]


def dae_corners(path):
    q = '{http://www.collada.org/2005/11/COLLADASchema}'
    root = ET.parse(path).getroot()
    unit = float(root.find(f'.//{q}unit').get('meter'))
    for node in root.iter(f'{q}node'):
        used = node.find(f'{q}instance_geometry')
        if used is None:
            continue
        matrix = node.find(f'{q}matrix')
        move = [float(x) for x in matrix.text.split()][3::4] if matrix is not None else [0, 0, 0]
        grow = [float(x) for x in node.findtext(f'{q}scale', '1 1 1').split()]
        mesh = root.find(f".//{q}geometry[@id='{used.get('url')[1:]}']/{q}mesh")
        source = mesh.find(f"{q}vertices/{q}input[@semantic='POSITION']").get('source')[1:]
        values = [float(x) for x in mesh.find(f"{q}source[@id='{source}']/{q}float_array").text.split()]
        yield [(min(values[i::3]) * grow[i] + move[i]) * unit for i in range(3)]
        yield [(max(values[i::3]) * grow[i] + move[i]) * unit for i in range(3)]


def check(folder, credited):
    """The model's size, or an AssertionError with what is wrong."""
    config = ET.parse(folder / 'model.config').getroot()
    model = ET.parse(folder / config.find('sdf').text).getroot().find('model')
    assert config.find('name').text == model.get('name') == folder.name, 'the names differ'
    assert any(fnmatch.fnmatch(folder.name, name) for name in credited), 'no line in CREDITS.md'

    corners = []
    for visual in model.iter('visual'):
        mesh = visual.find('geometry/mesh')
        if mesh is None:
            continue
        uri = mesh.find('uri').text
        path = PACKAGE.parent / uri[8:] if uri.startswith('model://') else folder / uri
        assert path.is_file(), f'{uri} is missing'
        for used in visual.iter():
            if used.tag.endswith('_map'):
                picture = PACKAGE.parent / used.text[8:] if used.text.startswith('model://') else folder / used.text
                assert picture.is_file(), f'{used.text} is missing'
        scale = [float(x) for x in mesh.findtext('scale', '1 1 1').split()]
        move = [float(x) for x in visual.findtext('pose', '0 0 0 0 0 0').split()]
        assert not any(move[3:]), 'the mesh is turned in the model file'
        found = glb_corners(path, mesh.findtext('submesh/name')) if path.suffix == '.glb' else dae_corners(path)
        corners += [[c[i] * scale[i] + move[i] for i in range(3)] for c in found]
    assert corners, 'no visible mesh'
    low, high = ([f(c[i] for c in corners) for i in range(3)] for f in (min, max))
    size = [h - l for l, h in zip(low, high)]
    assert SMALLEST <= max(size) <= (20 if folder.name in BUILDING else LARGEST), f'longest side is {max(size):.3f} m'

    shapes = [c.find('geometry')[0] for c in model.iter('collision')]
    assert len(shapes) == 1 and shapes[0].tag in ('box', 'cylinder'), 'needs one box or cylinder to bump into'
    pose = [float(x) for x in model.find('.//collision/pose').text.split()]
    if shapes[0].tag == 'box':
        shape = [float(x) for x in shapes[0].find('size').text.split()]
    else:
        along = 0 if pose[4] else 1 if pose[3] else 2
        shape = [2 * float(shapes[0].find('radius').text)] * 3
        shape[along] = float(shapes[0].find('length').text)
    for i in range(3):
        # The console's visible back wall is a plain box that sticks out of its mesh.
        slack = 0.12 if folder.name == 'console' else SLACK
        for mine, its in ((pose[i] - shape[i] / 2, low[i]), (pose[i] + shape[i] / 2, high[i])):
            assert abs(mine - its) <= slack, f'collision shape is {abs(mine - its):.3f} m off along {"xyz"[i]}'
    return size


def main():
    # A star alone explains the table; it would accept every model.
    credited = [n for n in re.findall(r'`([\w*]+)`', CREDITS.split('## Machines, furniture and tools')[1]) if n != '*']
    folders = sorted(p for p in (PACKAGE / 'models').iterdir() if p.is_dir())
    bad = 0
    for folder in folders:
        try:
            print(f'ok    {folder.name}: ' + ' x '.join(f'{x:.2f}' for x in check(folder, credited)) + ' m')
        except (AssertionError, OSError, AttributeError) as error:
            bad += 1
            print(f'FAIL  {folder.name}: {error}')
    # Gazebo shows the first picture for every file with the same name.
    same = defaultdict(list)
    for path in PACKAGE.rglob('*'):
        if path.suffix in ('.jpg', '.png', '.dds'):
            same[path.name].append(path)
    for name in (n for n, paths in same.items() if len(paths) > 1):
        bad += 1
        print(f'FAIL  two texture files are called {name}')
    print(f'{len(folders)} models, {bad} problems')
    return 1 if bad or not folders else 0


CREDITS = (ROOT / 'CREDITS.md').read_text()
if __name__ == '__main__':
    sys.exit(main())
