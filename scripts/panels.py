"""Shapes of the electrical panels, the desk screen and the glossy cabinet. Used by prepare_models.py, inside Blender.

There is no free model of a switch cabinet as in data/reference/A_modern/control_panel.jpg, so its plain steel parts are
built here from boxes. Its switches, buttons and levers are parts of a downloaded one, the "Electrical Box".
Each function returns {look: [objects]}. Front looks to -y, zero is the middle of the floor or wall side.
"""
import math
import xml.etree.ElementTree as ET

import bmesh
import bpy
from mathutils import Matrix, Vector

from panel_labels import CELLS, LABELS

FUEL = None  # folder of the downloads, set by prepare_models.py
WIDE, DEEP, ROWS, ROW, PLINTH = 1.5, 0.40, 4, 0.5, 0.1  # m: the cabinet wall has 3 columns of 0.5 m
COLUMNS = (-0.5, 0.0, 0.5)
FACE = -DEEP / 2 - 0.02  # y of the front of the doors
HIGH = PLINTH + ROWS * ROW + 0.1
CEILING = 3.95
# Doors with a switch box and a lever: name of the label, column, row from below. The last column has the main switch.
DOORS = [('PUMP P-101', 0, 0), ('PUMP P-102', 0, 1), ('GENERATOR', 0, 2), ('LIGHTING', 0, 3),
         ('PUMP P-103', 1, 0), ('AIR DUCT', 1, 1), ('VALVES EAST', 1, 2), ('SPARE 1', 1, 3),
         ('VALVES WEST', 2, 2), ('SPARE 2', 2, 3)]
LOW_ROWS = 2  # in these rows, at the robot's height, the switch boxes and levers are models of their own
SWITCH_X, LEVER_X = -0.12, 0.09  # m from the middle of a door


def new(name, mesh):
    data = bpy.data.meshes.new(name)
    mesh.to_mesh(data)
    mesh.free()
    o = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(o)
    return o


def project(mesh, patch):
    """Lay a picture of `patch` metres over the shape, from the side each face looks to."""
    layer = mesh.loops.layers.uv.verify()
    for face in mesh.faces:
        axis = max(range(3), key=lambda i: abs(face.normal[i]))
        a, b = ((1, 2), (0, 2), (0, 1))[axis]
        for loop in face.loops:
            loop[layer].uv = (loop.vert.co[a] / patch, loop.vert.co[b] / patch)


def box(low, high, edge=0.003, patch=1.0):
    """A box with its edges cut off a little, so they catch the light."""
    mesh = bmesh.new()
    bmesh.ops.create_cube(mesh, size=1)
    low, high = Vector(low), Vector(high)
    for v in mesh.verts:
        v.co = [(low[i] + high[i]) / 2 + v.co[i] * (high[i] - low[i]) for i in range(3)]
    if edge:
        bmesh.ops.bevel(mesh, geom=mesh.edges[:], offset=edge, segments=2, affect='EDGES', profile=0.5)
    mesh.normal_update()
    project(mesh, patch)
    return new('box', mesh)


def round_part(centre, radius, length, axis='Y', sides=16):
    mesh = bmesh.new()
    bmesh.ops.create_cone(mesh, cap_ends=True, segments=sides, radius1=radius, radius2=radius, depth=length)
    turn = {'X': Matrix.Rotation(math.pi / 2, 4, 'Y'), 'Y': Matrix.Rotation(math.pi / 2, 4, 'X'), 'Z': Matrix()}[axis]
    mesh.transform(Matrix.Translation(centre) @ turn)
    for face in mesh.faces:
        face.smooth = len(face.verts) == 4
    mesh.normal_update()
    project(mesh, 1.0)
    return new('round', mesh)


def tube(points, radius, bend=0.12):
    """A pipe through these points with round bends."""
    path = [Vector(points[0])]
    points = [Vector(p) for p in points]
    for a, b, c in zip(points, points[1:], points[2:]):
        start, end = b + (a - b).normalized() * bend, b + (c - b).normalized() * bend
        n = max(1, math.ceil((b - a).angle(c - b) / math.radians(15) - 1e-6))  # a slight bend needs few rings
        path += [start.lerp(b, t).lerp(b.lerp(end, t), t) for t in (k / n for k in range(n + 1))] if n > 1 else [b]
    path.append(points[-1])
    curve = bpy.data.curves.new('tube', 'CURVE')
    curve.dimensions, curve.bevel_depth, curve.bevel_resolution = '3D', radius, 3
    line = curve.splines.new('POLY')
    line.points.add(len(path) - 1)
    for p, place in zip(line.points, path):
        p.co = (*place, 1)
    o = bpy.data.objects.new('tube', curve)
    bpy.context.collection.objects.link(o)
    mesh = bmesh.new()
    mesh.from_mesh(o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh())
    for face in mesh.faces:
        face.smooth = True
    mesh.normal_update()
    project(mesh, 1.0)
    bpy.data.objects.remove(o)
    return new('tube', mesh)


def label(name, x, y, z, high, wide=None):
    """A label that looks to -y, with its middle here. Its width follows from its cells, or give it."""
    column, row, across, down = LABELS[name]
    wide = wide or high * across / down
    mesh = bmesh.new()
    layer = mesh.loops.layers.uv.verify()
    ends = [(0, 0), (1, 0), (1, 1), (0, 1)]
    face = mesh.faces.new([mesh.verts.new((x + (u - 0.5) * wide, y, z + (v - 0.5) * high)) for u, v in ends])
    for loop, (u, v) in zip(face.loops, ends):
        loop[layer].uv = ((column + u * across) / CELLS, 1 - (row + (1 - v) * down) / CELLS)
    mesh.normal_update()
    return new('label', mesh)


def read_dae(path):
    """The one mesh of a .dae file: for each corner of its triangles the numbers of its point, picture place and direction, and these lists."""
    q = '{http://www.collada.org/2005/11/COLLADASchema}'
    root = ET.parse(path).getroot()
    unit = float(root.find(f'.//{q}unit').get('meter'))
    shape = root.find(f'.//{q}geometry/{q}mesh')
    values = {s.get('id'): [float(v) for v in s.findtext(f'{q}float_array').split()] for s in shape.iter(f'{q}source')}
    points = values[shape.find(f'{q}vertices/{q}input').get('source')[1:]]
    triangles = shape.find(f'{q}triangles')
    inputs = {i.get('semantic'): (int(i.get('offset')), i.get('source')[1:]) for i in triangles.findall(f'{q}input')}
    numbers = [int(v) for v in triangles.findtext(f'{q}p').split()]
    step = max(offset for offset, _ in inputs.values()) + 1
    corners, places, ways = (numbers[inputs[kind][0]::step] for kind in ('VERTEX', 'TEXCOORD', 'NORMAL'))
    uvs, normals = (values[inputs[kind][1]] for kind in ('TEXCOORD', 'NORMAL'))
    return (corners, [[v * unit for v in points[i:i + 3]] for i in range(0, len(points), 3)]), \
        (places, [uvs[i:i + 2] for i in range(0, len(uvs), 2)]), (ways, [normals[i:i + 3] for i in range(0, len(normals), 3)])


def load_dae(path, name):
    """The mesh of a .dae file, with its picture places. Blender 5 cannot read this format any more."""
    (corners, points), (places, uvs), _ = read_dae(path)
    data = bpy.data.meshes.new(name)
    data.from_pydata(points, [], [corners[i:i + 3] for i in range(0, len(corners), 3)])
    for loop, t in zip(data.uv_layers.new(name='UVMap').data, places):
        loop.uv = uvs[t]
    o = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(o)
    return o


# Parts of the "Electrical Box", found by their middle (x, z in cm in the download).
PARTS = {'body': (-1.7, 0), 'button_grey': (8.1, 11), 'plate': (-7, 10.85), 'boss': (-7, 10.8), 'red': (4.35, 16.85),
         'green': (9.8, 16.85), 'bar': (-3.05, 10.85), 'handle': (14.4, -0.1)}


def switch_parts():
    """The parts of the download as separate shapes, each with its zero in the middle of its back (its largest y)."""
    whole = load_dae(FUEL / 'Electrical_Box/meshes/Electrical Box.dae', 'switch')
    mesh = bmesh.new()
    mesh.from_mesh(whole.data)
    bpy.data.objects.remove(whole)
    bmesh.ops.remove_doubles(mesh, verts=mesh.verts, dist=1e-5)
    left, found = set(mesh.verts), {}
    while left:
        part, todo = set(), [left.pop()]
        while todo:
            v = todo.pop()
            part.add(v)
            near = {e.other_vert(v) for e in v.link_edges} & left
            left -= near
            todo += near
        low, high = ([f(v.co[i] for v in part) for i in range(3)] for f in (min, max))
        x, z = (low[0] + high[0]) * 50, (low[2] + high[2]) * 50
        name = min(PARTS, key=lambda n: math.dist((x, z), PARTS[n]) + 50 * ((n == 'body') != (len(part) > 100))
                   + 50 * ((n == 'plate') != (len(part) == 40)) * (n in ('plate', 'boss')))
        assert name not in found, f'two parts are {name}'
        keep = {v.index for v in part}
        one = mesh.copy()
        one.verts.ensure_lookup_table()
        bmesh.ops.delete(one, geom=[v for v in one.verts if v.index not in keep], context='VERTS')
        one.transform(Matrix.Translation((-x / 100, -high[1], -z / 100)))
        for face in one.faces:
            face.smooth = name not in ('bar', 'handle')
        for edge in one.edges:
            edge.smooth = len(edge.link_faces) == 2 and edge.calc_face_angle(0) < 0.6
        found[name] = new(name, one)
    assert len(found) == len(PARTS), f'missing: {set(PARTS) - set(found)}'
    return found


def part(parts, name, place, scale, turn=0):
    """A copy of a part. scale: one number or (x, y, z); turn: around y, in degrees."""
    o = parts[name].copy()
    o.data = o.data.copy()
    bpy.context.collection.objects.link(o)
    scale = scale if isinstance(scale, tuple) else (scale,) * 3
    o.data.transform(Matrix.Translation(place) @ Matrix.Rotation(math.radians(turn), 4, 'Y') @ Matrix.Diagonal((*scale, 1)))
    return o


def merge(looks, more):
    for look, objects in more.items():
        looks.setdefault(look, []).extend(objects)
    return looks


def switch(parts, x=0, y=0, z=0, turn=40):
    """The black box with a counter, a red and a green button and a knob. Zero: its middle, on the door."""
    f = y - 0.062  # its front
    return {'switch': [part(parts, 'body', (x, y + 0.078, z), (0.36, 0.5, 0.55)),
                       part(parts, 'red', (x - 0.034, f + 0.004, z + 0.024), 1.45), part(parts, 'green', (x + 0.034, f + 0.004, z + 0.024), 1.45),
                       part(parts, 'boss', (x, f, z - 0.084), 0.85), part(parts, 'bar', (x, f - 0.014, z - 0.084), 0.58, turn)],
            'white': [turned_box((x, z - 0.084), (0.004, f - 0.0305, -0.004), (0.031, f - 0.0280, 0.004), turn)],
            'labels': [label('counter', x, f - 0.001, z + 0.105, 0.032), label('on_off', x, f - 0.001, z + 0.070, 0.022),
                       label('mode', x, f - 0.001, z - 0.071, 0.116, 0.118)]}


def lever(parts, x=0, y=0, z=0, turn=8, size=1.0):
    """A black lever that turns, on a round boss, with a ring at its end. Zero: its middle, on the door."""
    s = 1.25 * size
    a, reach = math.radians(turn), 0.112 * s
    end = x + reach * math.cos(a), y - 0.046 * s, z - reach * math.sin(a)
    return {'switch': [part(parts, 'boss', (x, y, z), (s, 1.7 * s, s)),
                       part(parts, 'bar', (x + 0.045 * s * math.cos(a), y - 0.034 * s, z - 0.045 * s * math.sin(a)), (1.1 * s, 0.9 * s, 1.7 * s), turn)],
            'black': [ring(end, 0.025 * s, 0.014 * s, 0.028 * s)]}


def ring(centre, outer, inner, thick):
    """A flat ring that looks to -y, with a hole through it."""
    mesh = bmesh.new()
    loops = [[mesh.verts.new((centre[0] + r * math.cos(k * math.pi / 12), centre[1] + d, centre[2] + r * math.sin(k * math.pi / 12)))
              for k in range(24)] for r, d in ((outer, -thick / 2), (outer, thick / 2), (inner, thick / 2), (inner, -thick / 2))]
    for one, other in zip(loops, loops[1:] + loops[:1]):
        for k in range(24):
            mesh.faces.new((one[k], one[(k + 1) % 24], other[(k + 1) % 24], other[k]))
    bmesh.ops.recalc_face_normals(mesh, faces=mesh.faces[:])
    mesh.normal_update()
    project(mesh, 1.0)
    return new('ring', mesh)


def turned_box(centre, low, high, turn):
    """A box turned around y at centre (x, z). low and high: from that centre, y as it is."""
    o = box(low, high, 0)
    o.data.transform(Matrix.Translation((centre[0], 0, centre[1])) @ Matrix.Rotation(math.radians(turn), 4, 'Y'))
    return o


def screw(x, z, y=FACE):
    """A bolt that holds a door, as thick as a thumb."""
    return [round_part((x, y - 0.002, z), 0.013, 0.004), round_part((x, y - 0.012, z), 0.009, 0.022)]


def door(name, x, z0, z1):
    """A door with its name, its data plate and its bolts. The hinges are not seen."""
    left, right = x - ROW / 2 + 0.002, x + ROW / 2 - 0.044
    looks = {'panel': [box((left, FACE, z0 + 0.002), (right, -DEEP / 2 + 0.01, z1 - 0.002), 0.004)],
             'steel': [o for z in (z0 + 0.05, z1 - 0.05) for o in screw(right - 0.022, z)],
             'black': [round_part((right - 0.03, FACE - 0.004, (z0 + z1) / 2 - 0.12), 0.011, 0.012)]}
    looks['labels'] = [label(name, x - 0.13, FACE - 0.0015, z1 - 0.055, 0.045)]
    return looks


def panel_wall():
    """The cabinet: 3 columns of doors, 1.5 x 2.2 m. The switches at the robot's height are models of their own."""
    parts = switch_parts()
    w = WIDE / 2
    looks = {'panel': [box((-w, -DEEP / 2 + 0.02, PLINTH), (w, DEEP / 2, HIGH), 0.004),
                       box((-w, FACE, HIGH - 0.095), (w, -DEEP / 2 + 0.03, HIGH), 0.004)],
             'black': [box((-w + 0.01, -DEEP / 2 + 0.04, 0), (w - 0.01, DEEP / 2 - 0.01, PLINTH), 0),
                       box((-w + 0.005, -DEEP / 2 + 0.005, PLINTH), (w - 0.005, -DEEP / 2 + 0.03, HIGH - 0.09), 0)],  # seen in the gaps
             'steel': [], 'labels': [], 'switch': []}
    for x in COLUMNS:  # the narrow strip at the right of each column
        looks['panel'].append(box((x + ROW / 2 - 0.041, FACE + 0.002, PLINTH), (x + ROW / 2 - 0.002, -DEEP / 2 + 0.01, HIGH - 0.1), 0.003))
        for k in range(ROWS + 1):
            looks['steel'] += screw(x + ROW / 2 - 0.021, PLINTH + 0.04 + k * 0.48)
    for name, column, row in DOORS:
        x, z0 = COLUMNS[column], PLINTH + row * ROW
        merge(looks, door(name, x, z0, z0 + ROW))
        z = z0 + switch_height()
        looks['black'] += [box((x + LEVER_X - 0.028, FACE - 0.002, z - 0.155), (x + LEVER_X + 0.028, FACE + 0.01, z + 0.155), 0),
                           box((x + SWITCH_X - 0.072, FACE - 0.002, z - 0.145), (x + SWITCH_X + 0.072, FACE + 0.01, z + 0.145), 0)]
        looks['labels'] += [label('on', x + LEVER_X, FACE - 0.003, z + 0.115, 0.07, 0.05), label('off', x + LEVER_X, FACE - 0.003, z - 0.115, 0.07, 0.05),
                            label('data', x + 0.155, FACE - 0.0015, z + 0.13, 0.065)]
        if row >= LOW_ROWS:
            merge(looks, switch(parts, x + SWITCH_X, FACE, z, turn=40 if row == 2 else -50))
            merge(looks, lever(parts, x + LEVER_X, FACE, z))
    # The main switch, two rows high, as in data/reference/B_blue/power_switch.jpg. Its lever is panel_main_lever.
    x, z0 = COLUMNS[2], PLINTH
    merge(looks, door('MAIN SUPPLY', x, z0, z0 + 2 * ROW))
    looks['white'] = [box((x - 0.135, FACE - 0.018, z0 + 0.42), (x + 0.085, FACE + 0.01, z0 + 0.70), 0.008)]
    looks['labels'] += [label('fan', x - 0.025, FACE - 0.0195, z0 + 0.56, 0.255), label('warning', x - 0.025, FACE - 0.0015, z0 + 0.24, 0.13),
                        label('data', x + 0.12, FACE - 0.0015, z0 + 0.24, 0.09)]
    for column, row in ((0, 0), (1, 1), (0, 2), (2, 2)):  # stickers of the last check
        looks['labels'].append(label('checked', COLUMNS[column] + 0.05, FACE - 0.0015, PLINTH + (row + 1) * ROW - 0.055, 0.055))
    looks['labels'].append(label('checked', x + 0.12, FACE - 0.0015, z0 + 0.84, 0.055))
    return looks


def switch_height():
    return 0.205  # m above the lower edge of a door


def panel_switch():
    return switch(switch_parts())


def panel_lever():
    return lever(switch_parts())


def panel_main_lever():
    return lever(switch_parts(), turn=14, size=1.35)


def clamp(x, y, z, radius):
    """A ring around an upright cable pipe."""
    return round_part((x, y, z), radius + 0.006, 0.025, 'Z')


def panel_conduits():
    """Cable pipes from the top of the cabinet to the ceiling, in front of the pipes on the wall. Zero as panel_wall."""
    looks = {'zinc': [], 'steel': []}
    for x, radius in ((-0.55, 0.017), (-0.43, 0.017), (-0.05, 0.026), (0.12, 0.017), (0.24, 0.017), (0.55, 0.030)):
        looks['zinc'] += [tube([(x, -0.1, HIGH - 0.02), (x, -0.1, CEILING)], radius), clamp(x, -0.1, HIGH + 0.015, radius + 0.004),
                          clamp(x, -0.1, 2.6, radius), clamp(x, -0.1, 3.55, radius)]
    for z in (2.58, 3.53):  # a rail behind them, on two arms from the wall
        looks['steel'] += [box((-0.72, -0.066, z), (0.72, -0.036, z + 0.041), 0.002)] \
            + [box((x - 0.02, -0.04, z), (x + 0.02, DEEP / 2, z + 0.041), 0.002) for x in (-0.66, 0.66)]
    return looks


def electric_boxes():
    """Three steel boxes on the wall, as in data/reference/B_blue/electrical_box.jpg. Zero: on the wall, at their lower edge."""
    looks = {'brushed': [box((0.02, -0.24, 0), (0.92, -0.01, 0.80), 0.006), box((0.012, -0.262, -0.008), (0.928, -0.236, 0.808), 0.008),
                         box((-0.37, -0.15, 0.80), (-0.02, -0.01, 1.12), 0.005)],
             'green': [box((-0.68, -0.19, 0.08), (-0.04, -0.01, 0.74), 0.005), box((-0.684, -0.206, 0.076), (-0.036, -0.186, 0.744), 0.006)],
             'steel': [], 'black': [round_part((-0.075, -0.207, 0.66), 0.011, 0.006)], 'white': [box((0.35, -0.275, 0.47), (0.61, -0.255, 0.66), 0.008)],
             'labels': [label('touch', 0.48, -0.2765, 0.565, 0.165), label('CONTROL PANEL', 0.44, -0.2635, 0.745, 0.06),
                        label('warning', 0.83, -0.2635, 0.72, 0.12), label('checked', 0.83, -0.2635, 0.10, 0.07)]}
    looks['steel'] += [box((0.922, -0.27, z), (0.945, -0.22, z + 0.04), 0.002) for z in (0.12, 0.38, 0.64)]  # clamps of the lid
    looks['steel'] += [box((x, -0.27, -0.022), (x + 0.04, -0.22, -0.004), 0.002) for x in (0.22, 0.62)]
    looks['steel'] += [round_part((0.012, -0.252, 0.10 + 0.2 * k), 0.009, 0.16, 'Z') for k in range(4)]  # hinges
    looks['steel'] += [box((-0.8, -0.03, 0.91), (1.05, -0.005, 0.951), 0.002)]
    return looks


def electric_conduits():
    """Cable pipes from the boxes up to the ceiling and down behind the desk to the floor. Zero: on the wall and floor."""
    base, looks = 1.32, {'zinc': [], 'steel': []}  # base: height of electric_boxes above the floor
    for x, low, radius in ((-0.60, 0.74, 0.015), (-0.48, 0.74, 0.015), (-0.29, 1.12, 0.012), (-0.10, 1.12, 0.015), (0.10, 0.80, 0.017),
                           (0.24, 0.80, 0.017), (0.52, 0.80, 0.030)):
        looks['zinc'] += [tube([(x, -0.06, base + low - 0.01), (x, -0.06, CEILING)], radius), clamp(x, -0.06, base + low + 0.015, radius + 0.004),
                          clamp(x, -0.06, 2.95, radius), clamp(x, -0.06, 2.25 if low < 1 else 2.55, radius)]
    for x, side in ((0.42, None), (0.50, -0.30), (0.58, -0.38)):  # down from the large box; two bend away to the left
        way = [(x, -0.06, base + 0.01), (x, -0.06, 0)] if side is None else \
            [(x, -0.06, base + 0.01), (x, -0.06, 1.02 + 2 * (x - 0.58)), (side, -0.06, 1.02 + 2 * (x - 0.58)), (side, -0.06, 0)]
        looks['zinc'] += [tube(way, 0.015, 0.1), clamp(x, -0.06, base - 0.02, 0.02)]
    looks['steel'] += [box((-0.8, -0.03, 2.93), (0.9, -0.005, 2.971), 0.002)]
    return looks


def wavefront(file):
    """A .obj file of the downloads, as one shape turned so that its front looks to -y."""
    bpy.ops.object.select_all(action='DESELECT')
    bpy.ops.wm.obj_import(filepath=str(FUEL / file), forward_axis='Y', up_axis='Z')
    return bpy.context.selected_objects[0]


def desk_screen():
    """The monitor. Its screen gets the picture places, so it shows one fixed picture."""
    o = wavefront('MonitorAndKeyboard/meshes/monitor.obj')
    glass = [i for i, m in enumerate(o.data.materials) if m.name.split('.')[0] == 'metal'][0]
    looks = {}
    for look, keep in (('desk_picture', True), ('black', False)):
        mesh = bmesh.new()
        mesh.from_mesh(o.data)
        bmesh.ops.delete(mesh, geom=[f for f in mesh.faces if (f.material_index == glass) != keep], context='FACES')
        if keep:
            layer = mesh.loops.layers.uv.verify()
            ys, zs = ([v.co[i] for v in mesh.verts] for i in (1, 2))
            for loop in (loop for f in mesh.faces for loop in f.loops):
                loop[layer].uv = ((max(ys) - loop.vert.co.y) / (max(ys) - min(ys)), (loop.vert.co.z - min(zs)) / (max(zs) - min(zs)))
        mesh.transform(Matrix.Scale(0.17, 4) @ Matrix.Rotation(math.pi / 2, 4, 'Z') @ Matrix.Translation((0, 0.08, 0)))
        looks[look] = [new(look, mesh)]
    bpy.data.objects.remove(o)
    looks['black'].append(tube([(0.02, 0.02, 0.2), (0.02, 0.12, 0.1), (0.12, 0.30, 0.012), (0.12, 0.42, 0.012)], 0.004, 0.04))
    return looks


def desk_keyboard():
    o = wavefront('MonitorAndKeyboard/meshes/keyboard.obj')
    o.data.transform(Matrix.Scale(0.16, 4) @ Matrix.Rotation(math.pi / 2, 4, 'Z') @ Matrix.Translation((0, 0.067, 0)))
    return {'black': [o]}


def desk():
    """The downloaded desk, with shiny paint. Zero: the middle of its floor side."""
    bpy.ops.object.select_all(action='DESELECT')
    bpy.ops.import_scene.gltf(filepath=str(FUEL.parent / 'polyhaven_2k/metal_office_desk/metal_office_desk.gltf'))
    objects = [o for o in bpy.context.selected_objects if o.type == 'MESH']
    points = [o.matrix_world @ v.co for o in objects for v in o.data.vertices]
    low, high = ([f(p[i] for p in points) for i in range(3)] for f in (min, max))
    for o in objects:
        o.data.transform(Matrix.Translation((-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2])) @ o.matrix_world)
        o.parent, o.matrix_world = None, Matrix()
    return {'desk': objects}


def glossy_cabinet():
    o = wavefront('MetalCabinet/meshes/MetalCabinet.obj')
    return {'cabinet': [o]}


def console_conduit():
    """Two cable pipes from the top of the console to the ceiling. Zero: on the wall and floor."""
    return {'zinc': [o for x in (-0.2, -0.08) for o in (tube([(x, -0.12, 1.9), (x, -0.12, CEILING)], 0.017), clamp(x, -0.12, 1.985, 0.022),
                                                       clamp(x, -0.12, 2.8, 0.017))],
            'steel': [box((-0.35, -0.105, 2.78), (0.07, -0.005, 2.821), 0.002)]}


BUILT = {f.__name__: f for f in (panel_wall, panel_switch, panel_lever, panel_main_lever, panel_conduits, electric_boxes,
                                 electric_conduits, desk, desk_screen, desk_keyboard, glossy_cabinet, console_conduit)}


def material(picture='', colour='1 1 1', rough=0.5, metal=0, shine=0.3, room=False, glow=False):
    """An SDF material. room: a faint fixed picture of a room is reflected in it. glow: the picture shines by itself."""
    files = 'model://ros2_car_description/textures/'
    maps = f'<albedo_map>{files}{picture}</albedo_map>' if picture else ''
    maps += f'<emissive_map>{files}{picture}</emissive_map>' if glow else ''
    maps += f'<environment_map>{files}boiler_room.dds</environment_map>' if room else ''
    return f'''
        <material>
          <ambient>{colour} 1</ambient><diffuse>{colour} 1</diffuse><specular>{shine} {shine} {shine} 1</specular>{'<emissive>0.9 0.9 0.9 1</emissive>' if glow else ''}
          <pbr><metal>{maps}<roughness>{rough}</roughness><metalness>{metal}</metalness></metal></pbr>
        </material>'''


LOOKS = {'panel': material('panel_paint.jpg', rough=0.25, metal=0.15, shine=0.8, room=True),
         'desk': material('desk_paint.jpg', rough=0.06, metal=0.4, shine=1, room=True),
         'green': material(colour='0.42 0.48 0.44', rough=0.25, metal=0.1, shine=0.8, room=True),
         'black': material(colour='0.02 0.02 0.022', rough=0.45),
         'white': material(colour='0.62 0.62 0.60', rough=0.4),
         'steel': material(colour='0.50 0.51 0.52', rough=0.35, metal=0.6, shine=0.6),
         'zinc': material('zinc_color.jpg', rough=0.45, metal=0.3),
         'brushed': material('brushed_steel.jpg', rough=0.38, metal=0.6, shine=0.8, room=True),
         'switch': material('switch_box.jpg', rough=0.45),
         'labels': material('panel_labels.png', rough=0.4),
         'desk_picture': material('screen_plant.png', colour='0.1 0.1 0.1', rough=0.1, shine=0.6, glow=True),
         'cabinet': material('cabinet_paint.jpg', rough=0.08, metal=0.25, shine=1, room=True)}
