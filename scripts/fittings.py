"""Small parts of a pump that are not pipes: meters, motor cable, feet of the pipe posts, floor drain. Used by prepare_models.py,
inside Blender. They become one shape with one set of pictures (1024 pixels), so three pumps would share it.

Places: x from the middle of the pump, y and z in the room, all in metres. The front looks to -y.
"""
import math
import pathlib

import bmesh
import bpy
from mathutils import Matrix, Vector

from panels import box, round_part, tube

PARTS = None  # folder of the downloaded parts, set by prepare_models.py
ROW = 7.2  # y of the middle line of the pumps
METERS = [(-1.30, 7.145, 0.90), (-0.81, 7.005, 1.05)]  # where their pipes end: on the inlet pipe, and beside the outlet of the pump
METER_WIDE = 0.10
VALVE_FOOT, POST = (-0.98, ROW), (-1.34, ROW)  # below the inlet valve; the white post below the inlet pipe, which was there already
DRAIN, DRAIN_WIDE = (-1.05, 6.885), 0.24  # the floor drain below the end of the drain pipe

# look: colour (0 to 1, as on the screen), roughness, metalness, how dirty it may get (0 to 1)
LOOKS = {'steel': ((0.52, 0.53, 0.53), 0.42, 0.7, 1.0), 'case': ((0.66, 0.66, 0.65), 0.30, 0.8, 0.35), 'brass': ((0.60, 0.46, 0.22), 0.38, 0.7, 0.6),
         'dial': ((0.90, 0.90, 0.87), 0.35, 0.0, 0.08), 'black': ((0.05, 0.05, 0.05), 0.5, 0.0, 0.0), 'red': ((0.62, 0.05, 0.04), 0.5, 0.0, 0.0),
         'rubber': ((0.075, 0.075, 0.08), 0.62, 0.0, 0.5), 'earth': ((0.30, 0.36, 0.10), 0.6, 0.0, 0.9), 'hole': ((0.02, 0.02, 0.02), 0.95, 0.0, 0.0)}
METER_LOOKS = {'02_-_Default': 'case', '07_-_Default': 'brass', 'Material_25': 'dial', 'Material_29': 'dial', 'Material_31': 'dial',
               'Material_26': 'black', 'Material_32': 'red'}  # '01_-_Default' is the glass: left out


def load_part(name):
    """The shapes of a downloaded part, with their places put into their points."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(pathlib.Path(PARTS) / f'{name}.glb'))
    added = [o for o in bpy.data.objects if o not in before]
    for o in (shapes := [o for o in added if o.type == 'MESH']):
        o.data.transform(o.matrix_world)
        o.parent, o.matrix_world = None, Matrix()
    for o in added:
        if o not in shapes:
            bpy.data.objects.remove(o)
    return shapes


def simpler(o, share):
    """The shape with only this share of its triangles."""
    mesh = bmesh.new()
    mesh.from_mesh(o.data)
    bmesh.ops.remove_doubles(mesh, verts=mesh.verts, dist=max(o.dimensions) * 1e-4)
    mesh.to_mesh(o.data)
    mesh.free()
    change = o.modifiers.new('simpler', 'DECIMATE')
    change.ratio = share
    small = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    o.modifiers.clear()
    o.data = small


def meters():
    """The downloaded meter, its stem at its back, at the end of each of the pipes in METERS. Looks to -y, a little up."""
    shapes = [o for o in load_part('gauge_steel') if o.data.materials[0].name.split('.')[0] in METER_LOOKS]
    points = [v.co for o in shapes for v in o.data.vertices]
    low, high = (Vector(f(p[i] for p in points) for i in range(3)) for f in (min, max))
    scale = METER_WIDE / (high.x - low.x)
    stem = Vector(((low.x + high.x) / 2, (low.y + high.y) / 2, low.z))
    parts = []
    for o in shapes:
        look = METER_LOOKS[o.data.materials[0].name.split('.')[0]]
        if len(o.data.polygons) > 500:
            simpler(o, 0.05 if len(o.data.polygons) > 10000 else 0.15)
        for (x, y, z), back in zip(METERS, (100, 0)):  # degrees: the pressure is lower before the pump than behind it
            one = o.copy()
            one.data = o.data.copy()
            bpy.context.collection.objects.link(one)
            one.data.transform(Matrix.Translation((x, y + 0.004, z)) @ Matrix.Rotation(math.pi / 2, 4, 'X') @ Matrix.Scale(scale, 4)
                               @ Matrix.Rotation(math.radians(back if look == 'red' else 0), 4, 'Z') @ Matrix.Translation(-stem))
            parts.append((look, one))
        bpy.data.objects.remove(o)
    return parts


def plate(x, y, wide, thick=0.010):
    """A steel plate on the floor with a bolt in each corner."""
    half, away = wide / 2, wide / 2 - 0.022
    parts = [box((x - half, y - half, 0), (x + half, y + half, thick), 0.002)]
    for a in (-away, away):
        for b in (-away, away):
            parts += [round_part((x + a, y + b, thick + 0.004), 0.011, 0.008, 'Z', 6), round_part((x + a, y + b, thick + 0.012), 0.005, 0.016, 'Z', 8)]
    return [('steel', o) for o in parts]


def valve_foot():
    """An adjustable foot: plate, pipe, threaded rod with two nuts, and a saddle below the inlet valve."""
    x, y = VALVE_FOOT
    parts = [round_part((x, y, 0.20), 0.030, 0.40, 'Z', 20), round_part((x, y, 0.40), 0.034, 0.02, 'Z', 20), round_part((x, y, 0.46), 0.013, 0.14, 'Z', 12),
             round_part((x, y, 0.42), 0.026, 0.020, 'Z', 6), round_part((x, y, 0.505), 0.026, 0.020, 'Z', 6),
             box((x - 0.045, y - 0.055, 0.522), (x + 0.045, y + 0.055, 0.545), 0.003)]
    return plate(x, y, 0.15) + [('steel', o) for o in parts]


def motor_cable():
    """From the box on the motor down to the concrete, over its edge and up behind the post to the switch. And a thin earth wire."""
    way = [(0.28, 7.10, 0.930), (0.28, 7.05, 0.928), (0.283, 7.01, 0.90), (0.295, 6.982, 0.83), (0.315, 6.968, 0.70), (0.345, 6.955, 0.55),
           (0.375, 6.935, 0.40), (0.405, 6.905, 0.30), (0.445, 6.880, 0.262), (0.505, 6.850, 0.260), (0.560, 6.815, 0.275), (0.605, 6.797, 0.33),
           (0.633, 6.792, 0.42), (0.637, 6.792, 0.80), (0.636, 6.775, 0.87), (0.632, 6.735, 0.905), (0.630, 6.70, 0.95)]
    gland, = load_part('cable_gland')
    low, high = (Vector(f(v.co[i] for v in gland.data.vertices) for i in range(3)) for f in (min, max))
    gland.data.transform(Matrix.Translation((0.28, 7.112, 0.930)) @ Matrix.Rotation(math.pi / 2, 4, 'X') @ Matrix.Scale(0.034 / (high.x - low.x), 4))
    straps = [box((0.575, 6.779, z), (0.649, 6.803, z + 0.012), 0.002) for z in (0.50, 0.76)]
    wire = [(0.70, 6.985, 0.31), (0.70, 6.94, 0.30), (0.71, 6.90, 0.256), (0.72, 6.819, 0.254), (0.72, 6.819, 0.0)]
    return [('rubber', tube(way, 0.0085, 0.015)), ('black', gland), ('earth', tube(wire, 0.0028, 0.012)),
            ('brass', round_part((0.70, 6.980, 0.31), 0.010, 0.012, 'Y', 6))] + [('steel', o) for o in straps]


def drain():
    """The downloaded steel grid, made flat, in a frame over a dark hole."""
    x, y = DRAIN
    half = DRAIN_WIDE / 2
    grid, = load_part('floor_grid')
    low, high = (Vector(f(v.co[i] for v in grid.data.vertices) for i in range(3)) for f in (min, max))
    grid.data.transform(Matrix.Translation(-(low + high) / 2))
    size = high - low
    grid.data.transform(Matrix.Translation((x, y, 0.0085)) @ Matrix.Diagonal((2 * (half - 0.008) / size.x, 2 * (half - 0.008) / size.y, 0.011 / size.z, 1)))
    frame = [box((x - half, y + s * half - 0.006, 0), (x + half, y + s * half + 0.006, 0.016), 0.002) for s in (-1, 1)] \
        + [box((x + s * half - 0.006, y - half, 0), (x + s * half + 0.006, y + half, 0.016), 0.002) for s in (-1, 1)]
    return [('steel', o) for o in (grid, *frame)] + [('hole', box((x - half, y - half, 0), (x + half, y + half, 0.0025), 0))]


def clamps():
    """Six steel plates with a nut that hold the pump's frame on the concrete."""
    parts = []
    for x in (-0.6, 0, 0.6):
        for y in (ROW - 0.255, ROW + 0.255):
            parts += [box((x - 0.030, y - 0.032, 0.250), (x + 0.030, y + 0.032, 0.262), 0.002), round_part((x, y, 0.265), 0.021, 0.006, 'Z', 16),
                      round_part((x, y, 0.277), 0.017, 0.018, 'Z', 6), round_part((x, y, 0.290), 0.009, 0.030, 'Z', 10)]
    return [('steel', o) for o in parts]


def shapes():
    """(look, object) of all parts."""
    return meters() + valve_foot() + plate(*POST, 0.15, 0.008) + motor_cable() + drain() + clamps()


def flat_pictures(o):
    """Give every face its own place in one picture, all at the same scale."""
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.002)
    bpy.ops.object.mode_set(mode='OBJECT')


def check_valve():
    """The round valve with a bolted lid of the thick pipe after pump 3: 0.368 m long, its pipe along z, its lid to -y, zero in
    the middle. Its picture is that of the short standing blue pipes: their rusty ends lie on its two flanges."""
    from dirt import STRIPS
    shapes = load_part('check_valve')
    scale, half = 0.368 / 0.230, 0.184
    for turn in range(8):  # its flanges have 8 holes and no bolts
        a = math.pi * (turn + 0.5) / 4
        for end in (-1, 1):
            shapes.append(round_part((end * 0.0935, 0.0625 * math.cos(a), 0.0625 * math.sin(a)), 0.0085, 0.009, 'X', 6))
    for o in shapes:
        o.data.transform(Matrix.Rotation(math.pi / 2, 4, 'Z') @ Matrix.Rotation(-math.pi / 2, 4, 'Y') @ Matrix.Scale(scale, 4))
    bpy.ops.object.select_all(action='DESELECT')
    for o in shapes:
        o.data.materials.clear()
        o.select_set(True)
    bpy.context.view_layer.objects.active = shapes[0]
    bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    mesh = bmesh.new()
    mesh.from_mesh(o.data)
    mesh.normal_update()
    layer = mesh.loops.layers.uv.verify()
    strip = STRIPS.index(('standing', 0.7))
    for face in mesh.faces:
        side = max(range(3), key=lambda i: abs(face.normal[i]))
        middle = face.calc_center_median()
        flange, bolt = abs(middle.z) > half - 0.045, middle.y < -0.215 and face.calc_area() < 2e-4
        for loop in face.loops:
            x, y, z = loop.vert.co
            if side == 2:  # flange faces, bolt heads
                u, v = 0.02 + math.hypot(x, y) / 0.7, math.atan2(y, x) / (2 * math.pi) + 0.5
                u = u if z < 0 else 1 - u
            else:
                u = 0.5 - z / 0.7 if not flange else (half - abs(z)) / 0.7 if z > 0 else 1 - (half - abs(z)) / 0.7
                u, v = 0.02 + 0.03 * (z % 1) if bolt else u, 0.40 + (x if side == 1 else -y - 0.05) / 0.42
            loop[layer].uv = min(max(u, 0.002), 0.998), (strip + min(max(v, 0.004), 0.996)) / len(STRIPS)
    mesh.to_mesh(o.data)
    mesh.free()
    return o
