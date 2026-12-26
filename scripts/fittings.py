"""Small parts that are not pipes: meters, cables, feet, clamps, floor drain, chain. Used by prepare_models.py, inside Blender.
One shape for each place in SETS; all of them share one set of pictures.

Places in metres. At a pump x counts from its middle, y and z in the room; at the pipe island all three in the room. The front looks to -y.
"""
import math
import pathlib

import bmesh
import bpy
from mathutils import Matrix, Vector

from panels import box, round_part, tube

PARTS = None  # folder of the downloaded parts, set by prepare_models.py
ROW = 7.2  # y of the middle line of the pumps
# Where the pipes of the meters end, the turn of the needle, and the way the meter looks: 0 is to -y, 90 to +x (both in degrees). The
# pressure is lower before a pump than behind it.
METERS = {'pump_fittings': [(-1.30, 7.145, 0.90, 100, 0), (-0.81, 7.005, 1.05, 0, 0)],  # on the inlet pipe, beside the outlet of the pump
          'pump_1_fittings': [(-1.60, 7.145, 1.05, 85, 0), (-0.33, 6.995, 1.00, 12, 0)],
          'pump_2_fittings': [(-1.32, 7.145, 0.93, 92, 0)],
          'tank_parts': [(-1.17, 5.125, 0.70, 35, 90), (-1.29, 3.24, 0.72, 60, 90)],  # small pump between the tanks, compressor
          'panel_parts': [], 'island_fittings': [(1.796, 2.37, 1.30, 40, -90), (3.55, 2.495, 1.22, 65, 0), (3.40, 3.455, 1.25, 25, 180)]}
METER_WIDE = 0.10
VALVE_FOOT, POST = (-0.98, ROW), (-1.34, ROW)  # below the inlet valve; the white post below the inlet pipe, which was there already
FOOT_HIGH = 0.545  # height of its top
TEE_FOOT, POST_1 = (-1.391, ROW), (-2.0, ROW)  # the same at pump 1
ISLAND_FEET = [(1.38, 2.62, 0.282), (5.20, 2.62, 0.643)]  # below two bends, with the height of the pipe there
RACK, RACK_LEVELS = (2.49, 3.25, 4.30), (0.3425, 0.7001, 1.4365, 1.7941)  # the posts of the island, and its pipes
# West side. A tank is 0.56 m in radius and stands on a base of 0.10 m; the middle of both, x and y.
TANKS, TANK_WIDE, BASE_TOP = ((-1.6, 5.75), (-1.6, 4.5)), 0.56, 0.10
LEVEL_ANGLE, LEVEL_OUT, LEVEL_LOW, LEVEL_HIGH, WATER = 45, 0.625, 0.50, 1.50, 1.35  # water level glass of tank 1: degrees from the east, m from the middle, heights
OVERFLOW = (5.38, 4.13)  # y of the overflow pipes of the tanks, x is -1.11: tanks.tank_fittings() ends them at 1.05 m
AIR = (-2.09, 3.66)  # x and y of the compressed air pipe on the west wall
AIR_LOW = 0.95
COOLING = (2.55, 1.07)  # y and z of the thin pipe between the thick ones
DRAIN, DRAIN_WIDE = (-1.05, 6.885), 0.24  # the floor drain below the end of the drain pipe

# look: colour (0 to 1, as on the screen), roughness, metalness, how dirty it may get (0 to 1)
LOOKS = {'steel': ((0.52, 0.53, 0.53), 0.42, 0.7, 1.0), 'case': ((0.66, 0.66, 0.65), 0.30, 0.8, 0.35), 'brass': ((0.60, 0.46, 0.22), 0.38, 0.7, 0.6),
         'dial': ((0.90, 0.90, 0.87), 0.35, 0.0, 0.08), 'black': ((0.05, 0.05, 0.05), 0.5, 0.0, 0.0), 'red': ((0.62, 0.05, 0.04), 0.5, 0.0, 0.0),
         'yellow': ((0.80, 0.60, 0.05), 0.55, 0.0, 0.5), 'water': ((0.30, 0.48, 0.52), 0.12, 0.0, 0.0), 'glass': ((0.74, 0.78, 0.77), 0.10, 0.0, 0.05),
         'grey': ((0.36, 0.39, 0.40), 0.6, 0.0, 0.8), 'hose': ((0.40, 0.41, 0.41), 0.45, 0.6, 0.6), 'rubber': ((0.075, 0.075, 0.08), 0.62, 0.0, 0.12), 'earth': ((0.30, 0.36, 0.10), 0.6, 0.0, 0.9), 'hole': ((0.02, 0.02, 0.02), 0.95, 0.0, 0.0)}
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


def meters(places):
    """The downloaded meter, its stem at its back, at the end of each of these pipes."""
    shapes = [o for o in load_part('gauge_steel') if o.data.materials[0].name.split('.')[0] in METER_LOOKS]
    points = [v.co for o in shapes for v in o.data.vertices]
    low, high = (Vector(f(p[i] for p in points) for i in range(3)) for f in (min, max))
    scale = METER_WIDE / (high.x - low.x)
    stem = Vector(((low.x + high.x) / 2, (low.y + high.y) / 2, low.z))
    parts = []
    for o in shapes:
        look = METER_LOOKS[o.data.materials[0].name.split('.')[0]]
        if len(o.data.polygons) > 500:
            simpler(o, 0.02 if len(o.data.polygons) > 10000 else 0.08)
        for x, y, z, back, way in places:
            one = o.copy()
            one.data = o.data.copy()
            bpy.context.collection.objects.link(one)
            one.data.transform(Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(way), 4, 'Z') @ Matrix.Translation((0, 0.004, 0))
                               @ Matrix.Rotation(math.pi / 2, 4, 'X') @ Matrix.Scale(scale, 4)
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


def foot(x, y, high=FOOT_HIGH, wide=0.15):
    """An adjustable foot: plate, threaded rod with two nuts, and a saddle at this height. Its pipe is foot_pipe() in prepare_models.py."""
    parts = [round_part((x, y, high - 0.145), 0.034, 0.02, 'Z', 32), round_part((x, y, high - 0.085), 0.013, 0.14, 'Z', 12),
             round_part((x, y, high - 0.125), 0.026, 0.020, 'Z', 6), round_part((x, y, high - 0.040), 0.026, 0.020, 'Z', 6),
             box((x - 0.045, y - 0.055, high - 0.023), (x + 0.045, y + 0.055, high), 0.003)]
    return plate(x, y, wide) + [('steel', o) for o in parts]


def gland(x, y, z, turn=0):
    """The end of a cable in a box or a motor. Its cable leaves to -y, or after a turn (degrees) of 90 to +x."""
    o, = load_part('cable_gland')
    low, high = (Vector(f(v.co[i] for v in o.data.vertices) for i in range(3)) for f in (min, max))
    o.data.transform(Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(turn), 4, 'Z') @ Matrix.Rotation(math.pi / 2, 4, 'X')
                     @ Matrix.Scale(0.034 / (high.x - low.x), 4))
    return [('black', o)]


def straps(low, high, heights):
    """Steel bands that hold a cable at a post, low and high: x and y of their corners."""
    return [('steel', box((*low, z), (*high, z + 0.012), 0.002)) for z in heights]


def motor_cable():
    """From the box on the motor down to the concrete, over its edge and up behind the post to the switch. And a thin earth wire."""
    way = [(0.28, 7.10, 0.930), (0.28, 7.05, 0.928), (0.283, 7.01, 0.90), (0.295, 6.982, 0.83), (0.315, 6.968, 0.70), (0.345, 6.955, 0.55),
           (0.375, 6.935, 0.40), (0.405, 6.905, 0.30), (0.445, 6.880, 0.262), (0.505, 6.850, 0.260), (0.560, 6.815, 0.275), (0.605, 6.797, 0.33),
           (0.633, 6.792, 0.42), (0.637, 6.792, 0.80), (0.636, 6.775, 0.87), (0.632, 6.735, 0.905), (0.630, 6.70, 0.95)]
    wire = [(0.70, 6.985, 0.31), (0.70, 6.94, 0.30), (0.71, 6.90, 0.256), (0.72, 6.819, 0.254), (0.72, 6.819, 0.0)]
    return [('rubber', tube(way, 0.0085, 0.015)), *gland(0.28, 7.112, 0.930), *earth_wire(wire), *straps((0.575, 6.779), (0.649, 6.803), (0.50, 0.76))]


def earth_wire(way):
    """The thin green wire from the pump's frame to the floor. way: starts at the frame."""
    x, y, z = way[0]
    return [('earth', tube(way, 0.0028, 0.012)), ('brass', round_part((x, y - 0.005, z), 0.010, 0.012, 'Y', 6))]


def cables_1():
    """Pump 1: the cable lies on the concrete in a bend before it goes over the edge to its post."""
    way = [(0.28, 7.10, 0.930), (0.28, 7.05, 0.928), (0.275, 7.01, 0.90), (0.262, 6.982, 0.80), (0.250, 6.965, 0.60), (0.258, 6.950, 0.42),
           (0.300, 6.925, 0.30), (0.360, 6.895, 0.262), (0.460, 6.885, 0.260), (0.560, 6.900, 0.260), (0.650, 6.870, 0.262), (0.715, 6.835, 0.272),
           (0.760, 6.800, 0.30), (0.783, 6.792, 0.38), (0.787, 6.792, 0.60), (0.786, 6.775, 0.65), (0.780, 6.735, 0.695), (0.776, 6.70, 0.725)]
    wire = [(0.15, 6.985, 0.31), (0.15, 6.94, 0.30), (0.16, 6.90, 0.256), (0.17, 6.819, 0.254), (0.17, 6.819, 0.0)]
    return [('rubber', tube(way, 0.0085, 0.015)), *gland(0.28, 7.112, 0.930), *earth_wire(wire), *straps((0.725, 6.779), (0.799, 6.803), (0.43, 0.56))]


def cables_2():
    """Pump 2: a grey steel hose hangs from the motor to the post. And a pressure switch behind the pump's outlet, with its cable."""
    way = [(0.28, 7.10, 0.930), (0.28, 7.05, 0.928), (0.300, 7.00, 0.90), (0.350, 6.955, 0.82), (0.440, 6.905, 0.72), (0.550, 6.860, 0.655),
           (0.660, 6.825, 0.63), (0.760, 6.805, 0.64), (0.840, 6.797, 0.69), (0.884, 6.792, 0.75), (0.887, 6.780, 0.85), (0.890, 6.745, 0.92), (0.892, 6.718, 0.955), (0.892, 6.714, 0.984)]
    wire = [(0.66, 6.985, 0.31), (0.66, 6.94, 0.30), (0.67, 6.90, 0.256), (0.68, 6.819, 0.254), (0.68, 6.819, 0.0)]
    x, y, z = PRESSURE_SWITCH
    thin = [(x + 0.03, y, z + 0.05), (x + 0.09, y, z + 0.045), (-0.18, 7.075, 0.93), (-0.02, 7.09, 0.89), (0.10, 7.11, 0.885), (0.18, 7.13, 0.90)]
    return [('hose', tube(way, 0.011, 0.015)), *gland(0.28, 7.112, 0.930), *earth_wire(wire), *straps((0.825, 6.779), (0.902, 6.803), (0.79,)),
            ('grey', box((x - 0.030, y - 0.026, z + 0.022), (x + 0.030, y + 0.026, z + 0.095), 0.006)), ('brass', round_part((x, y, z + 0.012), 0.014, 0.024, 'Z', 6)), ('black', box((x - 0.032, y - 0.028, z + 0.072), (x + 0.032, y + 0.028, z + 0.100), 0.006)),
            ('rubber', tube(thin, 0.0045, 0.02))]


def lifting_ring():
    """The steel ring on top of a motor, for lifting it."""
    bpy.ops.mesh.primitive_torus_add(location=(0.50, ROW, 0.842), rotation=(math.pi / 2, 0, 0), major_radius=0.026, minor_radius=0.0065, major_segments=20, minor_segments=8)
    ring = bpy.context.object
    ring.data.transform(ring.matrix_world)
    ring.matrix_world = Matrix()
    return [('steel', ring), ('steel', round_part((0.50, ROW, 0.804), 0.020, 0.022, 'Z', 16))]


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


PRESSURE_SWITCH = (-0.40, 7.06, 0.93)  # its lower side, at pump 2


def chain():
    """An endless chain over the high wheel at the west end of the island, to turn it from the floor (B_blue/blue_tanks_side.jpg)."""
    x, y, z, wide, low, pitch = 1.33, 2.862, 2.162, 0.144, 1.03, 0.024
    line = [Vector((x - wide, y, low + k * (z - low) / 60)) for k in range(60)] \
        + [Vector((x - wide * math.cos(a), y, z + wide * math.sin(a))) for a in (math.pi * k / 24 for k in range(24))] \
        + [Vector((x + wide, y, z - k * (z - low) / 60)) for k in range(60)] \
        + [Vector((x + wide * math.cos(a), y, low - 0.085 * math.sin(a))) for a in (math.pi * k / 24 for k in range(24))]
    around, left, parts = line + line[:1], 0, []
    for a, b in zip(around, around[1:]):
        way = b - a
        while left < way.length:
            bpy.ops.mesh.primitive_torus_add(major_radius=0.0085, minor_radius=0.0023, major_segments=8, minor_segments=4)
            link = bpy.context.object
            link.data.transform(Matrix.Translation(a + way.normalized() * left) @ way.to_track_quat('X', 'Y').to_matrix().to_4x4()
                                @ Matrix.Rotation(math.pi / 2 * (len(parts) % 2), 4, 'X') @ Matrix.Diagonal((1.75, 1, 1, 1)))
            parts.append(('steel', link))
            left += pitch
        left -= way.length
    return parts


def rack_bolts():
    """At the posts of the island: a bolt with a nut on both sides of each clamp, and an arm with a strap for the thin pipe."""
    parts, (y, z) = [], COOLING
    for n, x in enumerate(RACK):
        for k, level in enumerate(RACK_LEVELS):
            for side in (-0.094, 0.094) if k != 2 or n == 0 else ():  # the third pipe ends before the second post
                parts += [round_part((x, 2.55 + side, level - 0.075), 0.005, 0.12, 'Z', 8), round_part((x, 2.55 + side, level - 0.116), 0.011, 0.010, 'Z', 6),
                          round_part((x, 2.55 + side, level - 0.064), 0.011, 0.010, 'Z', 6), box((x - 0.014, 2.55 + min(side, 0.8 * side), level - 0.022), (x + 0.014, 2.55 + max(side, 0.8 * side), level - 0.014), 0)]
        if n < 2:
            parts += [box((x - 0.055, 2.425, z - 0.030), (x + 0.018, 2.650, z - 0.0165), 0.002), box((x - 0.012, y - 0.0195, z - 0.018), (x + 0.012, y + 0.0195, z + 0.0195), 0.004),
                      round_part((x, y - 0.034, z - 0.012), 0.009, 0.009, 'Z', 6), round_part((x, y + 0.034, z - 0.012), 0.009, 0.009, 'Z', 6)]
    return [('steel', o) for o in parts]


def island_cable():
    """From the small pump of the generator over the concrete and the floor to the post with the switch."""
    way = [(4.235, 3.10, 0.45), (4.280, 3.10, 0.45), (4.312, 3.115, 0.41), (4.330, 3.150, 0.27), (4.343, 3.190, 0.12), (4.365, 3.240, 0.022), (4.430, 3.330, 0.009),
           (4.520, 3.470, 0.009), (4.620, 3.560, 0.010), (4.690, 3.590, 0.030), (4.713, 3.583, 0.12), (4.713, 3.583, 0.80), (4.708, 3.565, 0.87), (4.705, 3.530, 0.93), (4.703, 3.505, 0.96), (4.703, 3.503, 0.984)]
    return [('rubber', tube(way, 0.0085, 0.015)), *gland(4.250, 3.10, 0.45, 90), *straps((4.701, 3.569), (4.775, 3.595), (0.32, 0.78))]


def rack_box():
    """A grey box on the first post of the island: one steel tube comes out of the floor, one goes up to the cable pipes."""
    x, y = 2.449, 2.400  # the front of the post
    return [('grey', box((x - 0.050, y - 0.055, 1.12), (x + 0.050, y, 1.26), 0.004)), ('grey', box((x - 0.054, y - 0.062, 1.116), (x + 0.054, y - 0.050, 1.264), 0.003)),
            *(('steel', round_part((x + a, y - 0.063, z), 0.005, 0.004, 'Y', 8)) for a in (-0.044, 0.044) for z in (1.126, 1.254)),
            *(('black', round_part((x, y - 0.028, z), 0.014, 0.022, 'Z', 6)) for z in (1.110, 1.270)),
            ('hose', tube([(x, y - 0.028, 0.0), (x, y - 0.028, 1.11)], 0.010)), ('hose', tube([(x, y - 0.028, 1.27), (x, y - 0.028, 2.02), (x, 2.42, 2.105)], 0.010, 0.02)),
            *straps((x - 0.022, y - 0.040), (x + 0.022, y + 0.002), (0.18, 0.88, 1.60, 1.95))]


def bolt(x, y, z):
    """A hexagonal nut on a threaded end, on a plate with its top at z."""
    return [('steel', round_part((x, y, z + 0.004), 0.011, 0.008, 'Z', 6)), ('steel', round_part((x, y, z + 0.012), 0.005, 0.016, 'Z', 8))]


def around(centre, angle, out, z):
    """A place beside a tank: degrees from the east, m from its middle, height."""
    return centre[0] + out * math.cos(math.radians(angle)), centre[1] + out * math.sin(math.radians(angle)), z


def level_glass():
    """Water level of tank 1: a glass tube before a white scale. Its taps are in tank_small_pipes()."""
    x, y, _ = around(TANKS[0], LEVEL_ANGLE, LEVEL_OUT, 0)
    middle = (LEVEL_LOW + LEVEL_HIGH) / 2
    parts = [('water', round_part((x, y, (LEVEL_LOW + WATER) / 2), 0.0085, WATER - LEVEL_LOW, 'Z', 16)),
             ('glass', round_part((x, y, (WATER + LEVEL_HIGH) / 2), 0.0085, LEVEL_HIGH - WATER, 'Z', 16))]
    parts += [('brass', round_part((x, y, z), 0.015, 0.035, 'Z', 6)) for z in (LEVEL_LOW, LEVEL_HIGH)]
    # Made with its front to +x, its zero in the middle of the tank, then turned.
    board = [('dial', box((LEVEL_OUT - 0.030, -0.032, LEVEL_LOW + 0.03), (LEVEL_OUT - 0.026, 0.032, LEVEL_HIGH - 0.03), 0.001))]
    for k in range(int(round((LEVEL_HIGH - LEVEL_LOW) / 0.05)) - 1):
        z = LEVEL_LOW + 0.05 * (k + 1)
        board.append(('black', box((LEVEL_OUT - 0.027, 0.012 if k % 2 else 0.021, z - 0.0015), (LEVEL_OUT - 0.0255, 0.030, z + 0.0015), 0)))
    board += [('steel', box((TANK_WIDE - 0.012, -0.015, z - 0.010), (LEVEL_OUT - 0.029, 0.015, z + 0.010), 0.001)) for z in (middle - 0.38, middle + 0.38)]
    for _, o in board:
        o.data.transform(Matrix.Translation((*TANKS[0], 0)) @ Matrix.Rotation(math.radians(LEVEL_ANGLE), 4, 'Z'))
    return parts + board


def tank_bolts():
    """Bolts in the plates that hold the straps, posts and pipes of the tanks, and a tightener in each strap. The plates are in tanks.py."""
    parts = []
    for cx, cy in TANKS:
        for angle in (-65, 25, 65, 150, 210):
            x, y, _ = around((cx, cy), angle, 0.60, 0)
            parts += bolt(x, y - 0.034, BASE_TOP + 0.012) + bolt(x, y + 0.034, BASE_TOP + 0.012)
            low, high = (Vector(around((cx, cy), angle, 0.572 + 0.028 * (1.90 - z) / 1.71, z)) for z in (0.88, 1.02))
            parts += [('steel', tube([low, high], 0.0075)), *(('brass', round_part(p, 0.0095, 0.012, 'Z', 6)) for p in (low, high))]
    for y in (4.845, 5.405):  # posts of the switch boxes
        parts += [b for dx in (-0.045, 0.045) for dy in (-0.045, 0.045) for b in bolt(-1.10 + dx, y + dy, BASE_TOP + 0.012)]
    for y in (4.715, 5.535):  # feet of the two dark pipes
        parts += [b for k in range(4) for b in bolt(-1.02 + 0.043 * math.cos(math.pi * (k + 0.5) / 2), y + 0.043 * math.sin(math.pi * (k + 0.5) / 2), BASE_TOP + 0.022)]
    for y in (2.16, 3.88):  # front posts of the platform
        parts += [b for dx in (-0.056, 0.056) for dy in (-0.056, 0.056) for b in bolt(-1.01 + dx, y + dy, BASE_TOP + 0.012)]
    for y, z in ((6.25, 0.32), (6.37, 0.32), (7.07, 0.62)):  # flanges of the pipe from tank 1 to the pumps
        parts += [('steel', round_part((-1.30 + 0.069 * math.cos(math.pi * (k + 0.5) / 4), y, z + 0.069 * math.sin(math.pi * (k + 0.5) / 4)), 0.0085, 0.040, 'Y', 6)) for k in range(8)]
    for y in OVERFLOW:  # where the overflow pipes go into the base
        parts += [('steel', round_part((-1.11, y, BASE_TOP + 0.005), 0.048, 0.010, 'Z', 32)), *(b for k in range(3) for b in bolt(-1.11 + 0.034 * math.cos(2.1 * k), y + 0.034 * math.sin(2.1 * k), BASE_TOP + 0.010))]
    collars = [(TANKS[0], LEVEL_ANGLE, 0.30, 0.021), (TANKS[0], LEVEL_ANGLE, 1.70, 0.021), (TANKS[1], -12.5, 0.33, 0.036)]
    for centre, angle, z, wide in collars:  # around the thin pipes that go into a tank
        collar = round_part((TANK_WIDE + 0.001, 0, z), wide, 0.012, 'X', 24)
        collar.data.transform(Matrix.Translation((*centre, 0)) @ Matrix.Rotation(math.radians(angle), 4, 'Z'))
        parts.append(('steel', collar))
    for y in (3.42, 3.86):  # feet of the ladder
        parts += [('steel', box((-1.050, y - 0.030, BASE_TOP), (-0.955, y + 0.030, BASE_TOP + 0.008), 0.002)), *bolt(-1.028, y, BASE_TOP + 0.008)]
    return parts


def tank_cables():
    """Motor cable of the small pump, a cable along the edge of the base to a box on the platform, and a level sensor on each lid."""
    motor = [(-1.135, 5.13, 0.285), (-1.115, 5.145, 0.340), (-1.080, 5.170, 0.370), (-1.045, 5.195, 0.420), (-1.028, 5.205, 0.520), (-1.022, 5.208, 0.70), (-1.022, 5.208, 1.165)]
    box_x, box_y = -1.010, 3.950
    along = [(-1.022, 4.900, 1.165), (-1.022, 4.900, 0.30), (-1.015, 4.890, 0.18), (-0.995, 4.850, 0.118), (-0.980, 4.78, 0.109), (-0.976, 4.60, 0.109),
             (-0.978, 4.25, 0.109), (-0.985, 4.05, 0.109), (-1.000, 3.975, 0.125), (-1.010, 3.955, 0.20), (box_x, box_y, 0.80)]
    parts = [('rubber', tube(motor, 0.0085, 0.02)), ('rubber', tube(along, 0.0085, 0.02))]
    parts += [('black', round_part((-1.022, y, 1.150), 0.014, 0.030, 'Z', 6)) for y in (4.900, 5.208)]
    parts += [('steel', box((-0.990, y - 0.007, BASE_TOP), (-0.963, y + 0.007, BASE_TOP + 0.0195), 0.002)) for y in (4.25, 4.60)]
    parts += [('black', box((-1.056, y - 0.0105, z), (-1.012, y + 0.0105, z + 0.008), 0.001)) for y in (4.900, 5.208) for z in (0.616, 1.096)]  # ties at the rails
    parts += [('grey', box((box_x - 0.045, 3.920, 0.80), (box_x + 0.045, 3.980, 0.94), 0.005)), ('grey', box((box_x - 0.049, 3.972, 0.796), (box_x + 0.049, 3.986, 0.944), 0.003)),
              ('black', round_part((box_x, box_y, 0.790), 0.013, 0.024, 'Z', 6)), ('steel', box((-1.030, 3.918, 0.40), (-0.995, 3.963, 0.412), 0.002))]
    for (cx, cy), pipe, top in ((TANKS[0], 5.535, 5.360), (TANKS[1], 4.715, 4.890)):
        side = 1 if top > pipe else -1
        x, y, z = cx + 0.10, cy, BASE_TOP + 2.13
        parts += [('brass', round_part((x, y, z + 0.015), 0.022, 0.05, 'Z', 6)), ('grey', round_part((x, y, z + 0.080), 0.040, 0.085, 'Z', 24)), ('red', round_part((x, y, z + 0.128), 0.042, 0.014, 'Z', 24)),
                  ('black', round_part((x + 0.045, y, z + 0.075), 0.010, 0.03, 'X', 6))]
        way = [(x + 0.05, y, z + 0.075), (x + 0.12, y, z + 0.075), (x + 0.24, y + 0.35 * (pipe - y), z + 0.03), (-1.10, y + 0.8 * (pipe - y), 2.13), (-1.022, pipe + side * 0.036, 1.98),
               (-1.022, pipe + side * 0.036, 1.72), (-1.022, top, 1.64), (-1.022, top, 1.538)]
        parts += [('rubber', tube(way, 0.0065, 0.05)), ('black', round_part((-1.022, top, 1.545), 0.012, 0.024, 'Z', 6)),
                  *(('black', round_part((-1.02, pipe, z), 0.0315, 0.008, 'Z', 24)) for z in (1.78, 1.94))]
    return parts


def compressor_parts():
    """Rubber hose from the compressor over the base to the air pipe on the wall, and yellow blocks that hold its wheel."""
    x, y = AIR
    hose = [(-1.285, 3.33, 0.56), (-1.255, 3.335, 0.55), (-1.235, 3.35, 0.48), (-1.225, 3.38, 0.35), (-1.225, 3.43, 0.20), (-1.24, 3.50, 0.125), (-1.30, 3.58, 0.112), (-1.42, 3.62, 0.112),
            (-1.58, 3.60, 0.112), (-1.70, 3.52, 0.112), (-1.80, 3.46, 0.112), (-1.92, 3.48, 0.112), (-2.02, 3.56, 0.118), (-2.07, 3.63, 0.17), (x, y, 0.30), (x, y, AIR_LOW - 0.02)]
    parts = [('rubber', tube(hose, 0.0115, 0.03)), ('brass', round_part((-1.292, 3.33, 0.56), 0.014, 0.03, 'X', 6)), ('brass', round_part((x, y, AIR_LOW - 0.01), 0.015, 0.05, 'Z', 6))]
    for low, high in ((2.285, 2.355), (2.645, 2.715)):  # on both sides of the wheel
        parts.append(('yellow', box((-1.42, low, BASE_TOP), (-1.34, high, BASE_TOP + 0.055), 0.008)))
    return parts


def wall_box(x, y, z, wide=0.13, high=0.16):
    """A grey box on the east wall with its lid, two screws and the ends of its cables. x: the wall."""
    return [('grey', box((x - 0.060, y - wide / 2, z - high / 2), (x, y + wide / 2, z + high / 2), 0.004)),
            ('grey', box((x - 0.070, y - wide / 2 - 0.004, z - high / 2 - 0.004), (x - 0.056, y + wide / 2 + 0.004, z + high / 2 + 0.004), 0.003)),
            *(('steel', round_part((x - 0.071, y + a * (wide / 2 - 0.012), z + a * (high / 2 - 0.012)), 0.005, 0.004, 'X', 8)) for a in (-1, 1))]


def panel_cables():
    """Beside the electrical panels: on the south side a box with a steel hose to the cabinet and a tube into the floor, on the north side
    the earth wire."""
    wall, y, side = 9.80, 0.44, 0.65  # x of the wall, y of the box, y of the cabinet's side
    hose = [(9.755, y, 0.50), (9.750, y, 0.42), (9.735, y + 0.015, 0.34), (9.700, y + 0.050, 0.285), (9.660, y + 0.105, 0.275), (9.630, y + 0.160, 0.30), (9.620, side - 0.02, 0.32), (9.620, side + 0.01, 0.32)]
    parts = wall_box(wall, y, 0.60) + [('hose', tube(hose, 0.011, 0.02)), ('black', round_part((9.755, y, 0.512), 0.016, 0.026, 'Z', 6)), ('black', round_part((9.620, side - 0.012, 0.32), 0.016, 0.026, 'Y', 6)),
                                       ('hose', tube([(9.775, y - 0.035, 0.0), (9.775, y - 0.035, 0.53)], 0.010))]
    parts += [('steel', box((9.763, y - 0.058, z), (wall - 0.018 if z < 0.12 else wall, y - 0.012, z + 0.014), 0.002)) for z in (0.20, 0.42)]
    north = 2.15
    wire = [(9.46, north + 0.004, 0.22), (9.46, north + 0.030, 0.215), (9.47, north + 0.042, 0.15), (9.49, north + 0.040, 0.04), (9.50, north + 0.040, 0.0)]
    parts += [('earth', tube(wire, 0.0035, 0.012)), ('brass', round_part((9.46, north + 0.006, 0.22), 0.011, 0.014, 'Y', 6))]
    return parts


def desk_cables():
    """Below the desk: a strip with sockets on the floor, two cables up to the desk and one to the wall."""
    x, y = 9.02, 5.95
    parts = [('dial', box((x - 0.028, y - 0.17, 0.002), (x + 0.028, y + 0.17, 0.042), 0.005)), ('red', box((x - 0.010, y + 0.130, 0.040), (x + 0.010, y + 0.155, 0.047), 0.002))]
    parts += [('black', round_part((x, y + dy, 0.0425), 0.020, 0.002, 'Z', 24)) for dy in (-0.12, -0.05, 0.02, 0.09)]
    for dy, end, bow in ((-0.05, 6.32, 0.06), (0.02, 6.25, -0.03)):  # plugs, and cables that hang from the desk
        parts.append(('black', box((x - 0.016, y + dy - 0.016, 0.042), (x + 0.016, y + dy + 0.016, 0.078), 0.004)))
        parts.append(('rubber', tube([(x, y + dy, 0.074), (x + 0.004, y + dy, 0.105), (x + 0.03, y + dy + 0.03, 0.125), (x + 0.08, y + dy + 0.10 + bow, 0.07), (x + 0.15, end - 0.08, 0.10),
                                      (x + 0.20, end - 0.01, 0.25), (x + 0.21, end, 0.45), (x + 0.21, end, 0.765)], 0.0045, 0.02)))
    parts.append(('rubber', tube([(x, y - 0.165, 0.022), (x + 0.01, y - 0.22, 0.012), (x + 0.08, y - 0.30, 0.007), (x + 0.25, y - 0.26, 0.007), (x + 0.45, y - 0.12, 0.007), (x + 0.70, y - 0.10, 0.007), (9.785, y - 0.10, 0.04), (9.788, y - 0.10, 0.20)], 0.0055, 0.03)))
    parts += [('dial', box((9.775, y - 0.14, 0.18), (9.80, y - 0.06, 0.26), 0.004)), ('black', box((9.755, y - 0.118, 0.19), (9.778, y - 0.082, 0.235), 0.004))]
    return parts


# model: its parts. The places of the thin pipes that belong to them are in prepare_models.py.
SETS = {
    'pump_fittings': lambda: foot(*VALVE_FOOT) + plate(*POST, 0.15, 0.008) + motor_cable() + drain() + clamps() + lifting_ring(),
    'pump_1_fittings': lambda: foot(*TEE_FOOT, 0.549) + plate(*POST_1, 0.15, 0.008) + cables_1() + plate(-0.32, 6.778, 0.09, 0.006) + clamps() + lifting_ring(),
    'pump_2_fittings': lambda: foot(-0.975, ROW, FOOT_HIGH, 0.13) + cables_2() + plate(-0.23, 6.778, 0.09, 0.006) + clamps() + lifting_ring(),
    'tank_parts': lambda: level_glass() + tank_bolts() + tank_cables() + compressor_parts(),
    'panel_parts': lambda: panel_cables() + desk_cables(),
    'island_fittings': lambda: [part for place in ISLAND_FEET for part in foot(*place)] + plate(2.30, 3.862, 0.09, 0.006) + rack_bolts() + rack_box() + island_cable() + chain()}


def shapes(name):
    """(look, object) of all parts of this set."""
    return meters(METERS[name]) + SETS[name]()


def flat_pictures(objects):
    """Give every face of these shapes its own place in one picture, all at the same scale."""
    bpy.ops.object.select_all(action='DESELECT')
    for o in objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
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
