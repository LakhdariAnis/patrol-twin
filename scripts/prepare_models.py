"""Makes the Gazebo models in ws/src/ros2_car_description/models/ from the downloads in data/candidates/.

Usage: blender -b --python-exit-code 1 -P scripts/prepare_models.py [-- <model> ...]   (no names = all)

Machines and tools: zero is the middle of the floor side, the front looks to -y. Pipe pieces keep the
zero of the download: a connecting end on the middle line of the pipe, so pieces can be joined by
numbers. The collision shape is one box or cylinder around the visible shape.
"""
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
import dirt  # noqa: E402  (Blender does not look in this folder by itself)
import fittings  # noqa: E402
import panels  # noqa: E402
import rounder  # noqa: E402
import tanks  # noqa: E402

SOURCE = ROOT / 'data/candidates'
panels.FUEL, fittings.PARTS = SOURCE / 'fuel', SOURCE / 'parts'
BUILT, LOOKS = {**panels.BUILT, **tanks.BUILT}, {**panels.LOOKS, **tanks.LOOKS}
PACKAGE = ROOT / 'ws/src/ros2_car_description'
MODELS = PACKAGE / 'models'

# model: (Poly Haven name, collision shape, axis to lay it flat). 2K textures when downloaded, else 1K.
OBJECTS = {
    'compressor': ('old_military_compressor', 'box', None),
    'barrel_red': ('Barrel_01', 'cylinder', None),
    'barrel_blue_plastic': ('Barrel_02', 'cylinder', None),
    'barrel_blue_steel': ('barrel_03', 'cylinder', None),
    'propane_tank': ('propane_tank', 'cylinder', None),
    'utility_box_blue': ('utility_box_01', 'box', None),
    'utility_box_green': ('utility_box_02', 'box', None),
    'power_box': ('power_box_01', 'box', None),
    'power_box_closed': ('power_box_01', 'box', None),
    'screen': ('Television_01', 'box', None),
    'rack': ('worn_metal_rack', 'box', None),
    'tool_cart': ('tool_cart', 'box', None),
    'tool_chest': ('metal_tool_chest', 'box', None),
    'toolbox': ('metal_toolbox', 'box', None),
    'adjustable_wrench': ('adjustable_wrench', 'box', 'X'),
    'pipe_wrench': ('pipe_wrench', 'box', 'X'),
    'crowbar': ('crowbar_01', 'box', 'Y'),
    'sledgehammer': ('sledgehammer_01', 'box', 'X'),
    'drill': ('Drill_01', 'box', None),
    'jerrycan_metal': ('metal_jerrycan', 'box', None),
    'jerrycan_plastic': ('plastic_jerrycan', 'box', None),
    'fire_extinguisher': ('korean_fire_extinguisher_01', 'box', None),
    'broom': ('plastic_broom', 'box', None),
    'hose': ('garden_hose_wall_mounted_01', 'box', None),
    'wet_floor_sign': ('WetFloorSign_01', 'box', None),
}
# Fuel: file, scale, box around it in the file's own metres (low corner, high corner), textures.
# The generator is 11.2 m long in its file and the valve 3.1 m tall. At 0.24 the generator leaves room for the
# pipes on the island; at 0.5 the valve's flange is as wide as the flanged pipes (0.21 m). The console is 2.6 m tall:
# at 0.75 its desk part is as high as a real one.
FUEL = {
    'pump': ('Pump/meshes/pump.dae', 1, (-0.242, -0.745, 0), (0.242, 0.745, 0.682)),
    'valve': ('Valve/meshes/Valve.dae', 0.5, (-0.305, -0.706, 0), (0.305, 0.211, 3.112)),
    'generator': ('Generator/base_visual.glb', 0.24, None, None),
    'console': ('Control_Console/meshes/console.dae', 0.75, (-0.894, -0.657, 0), (0.894, 0.343, 2.625)),
    'water_tower': ('Water_tower/meshes/water_tower.dae', 0.5, (-3.12, -3.12, -0.112), (3.12, 3.12, 23.22)),  # half: 11.6 m tall
}
STRAIGHT = ['20cm', '40cm', '60cm', '100cm', '200cm', 'thin_20cm', 'thin_60cm', 'thin_100cm', 'thin_200cm']
SHAPED = ['turn_short', 'turn_long', 'junction_t', 'junction_x', 's_curve_2', 'to_thin', 'valve_large',
          'valve_small_1', 'support', 'support_long', 'thin_turn_short', 'thin_junction_t', 'thin_valve_1',
          'thin_support']
FLANGED = {'flanged_straight_86cm': '01', 'flanged_straight_195cm': '02', 'flanged_offset': '03',
           'flanged_elbow': '04', 'flanged_uturn': '05', 'flanged_tee': '06', 'flanged_cross': '07',
           'flanged_valve': '08'}
# mesh file: (Poly Haven name, {model: name in the download})
PIPES = {f'pipes_{kind}.glb': ('modular_pipes', {f'pipe_{kind}_{p}': f'pipe_{p}_{kind}' for p in STRAIGHT + SHAPED})
         for kind in ('metal', 'pvc')}
PIPES['pipes_flanged.glb'] = ('modular_industrial_pipes_01',
                              {m: f'modular_industrial_pipes_01_pipe{n}' for m, n in FLANGED.items()})
# The same flanged pieces in blue paint, as in data/reference/B_blue. `blue_big_*` are 1.25 times as large:
# their flange (0.26 m) fits the pump's inlet. 181cm and 149cm are the 195 cm piece at another length.
BLUE = {**{m.replace('flanged', 'blue'): (n, 1) for m, n in FLANGED.items()},
        'blue_straight_181cm': ('02', (1, 1, 1.806 / 1.954)),
        'blue_big_straight_149cm': ('02', (1.25, 1.25, 1.489 / 1.954)),
        'blue_big_valve': ('08', 1.25), 'blue_big_elbow': ('04', 1.25),
        # A valve in two parts, so its wheel can go missing. The wheel is wider than in the download, as in B_blue.
        'blue_valve_body': ('08', 1), 'blue_valve_wheel': ('08', (1.45, 1.1, 1.45)),
        'blue_big_valve_body': ('08', 1.25), 'blue_big_valve_wheel': ('08', (1.6, 1.35, 1.6))}
# Straight pieces of any length, in m. Only the tube gets longer or shorter, the flanges keep their shape.
LENGTHS = {'blue_straight_25cm': 0.250, 'blue_straight_31cm': 0.310, 'blue_straight_55cm': 0.550,
           'blue_straight_75cm': 0.747, 'blue_straight_100cm': 0.997, 'blue_straight_114cm': 1.138,
           'blue_straight_55cm_lying': 0.550, 'blue_straight_186cm': 1.860, 'blue_straight_200cm': 2.001, 'blue_straight_214cm': 2.142}
BLUE.update({m: ('01' if length < 1 else '02', 1) for m, length in LENGTHS.items()})
LYING = {'blue_straight_55cm_lying'}  # single pieces that lie in the room with their -x side up: dust lies there
BIG_LENGTHS = {'blue_big_straight_285cm': 2.807, 'blue_big_straight_125cm': 1.248}
BLUE.update({m: ('02', 1.25) for m in BIG_LENGTHS})
LENGTHS.update(BIG_LENGTHS)
PIPES['pipes_blue.glb'] = ('modular_industrial_pipes_01',
                           {m: f'modular_industrial_pipes_01_pipe{n}' for m, (n, _) in BLUE.items()})
PIPES['cables.glb'] = ('modular_electric_cables', {m: m for m in (
    'cable_10cm', 'cable_straight_medium', 'cable_straight_long', 'cable_turn_short', 'cable_corner_towards')})
PIPES['cables.glb'][1].update({m: m for m in ('cable_lightswitch', 'cable_lightswitch_2')})
PIPES['lamp.glb'] = ('mounted_fluorescent_lights', {'lamp': 'mounted_fluorescent_lights_a'})
PIPES['pipes_metal.glb'][1]['pipe_hanger'] = 'pipe_support_metal'
# Thin steel pipes at a pump: small ones 33 mm thick (1 inch), tiny ones 18 mm. Their straight pieces are named by their length in the
# download, so that a piece of nearly the right length can be chosen.
THIN = {'small': 0.55, 'tiny': 0.30}
THIN_LENGTHS = (10, 20, 40, 60, 100)  # cm
THIN_PIECES = {**{f'straight_{n}': f'pipe_thin_{n}cm' for n in THIN_LENGTHS}, 'turn': 'pipe_thin_turn_short', 'tee': 'pipe_thin_junction_t',
               'tap_red': 'pipe_thin_valve_1', 'tap_lever': 'pipe_thin_valve_2', 'plug': 'pipe_thin_end', 'collar': 'pipe_to_thin',
               'holder': 'pipe_thin_support', 'holder_long': 'pipe_thin_support_long'}
PIPES['pipes_metal.glb'][1].update({f'{size}_{piece}': f'{its}_metal' for size in THIN for piece, its in THIN_PIECES.items()})
PIPES['pipes_metal.glb'][1]['foot_pipe'] = 'pipe_thin_40cm_metal'  # the foot below the inlet valve, 60 mm
PIPES['cables.glb'][1]['cable_plug_covered'] = 'cable_plug_covered'
SCALES = {**{m: s for m, (_, s) in BLUE.items()}, 'pipe_hanger': 1.45,  # fits around a flanged_* or blue_* pipe
          **{m: 1.6 for m in PIPES['cables.glb'][1]},  # 19 mm thick, like the cable pipes in the photos
          **{f'{size}_{piece}': scale for size, scale in THIN.items() for piece in THIN_PIECES},
          'cable_plug_covered': 1.6, 'cable_lightswitch': 1.9, 'cable_lightswitch_2': 1.9,  # the switch boxes on posts
          'lamp': (1.32, 3, 2.2)}  # 1.2 m long and wider, like the lamps in data/reference/A_modern

# The row of 3 pumps along the north wall. Pump n stands at x = PUMPS[n], y = ROW. Places in world coordinates.
PUMPS = (0.5, 3.0, 5.5)
ROW, WALL_LINE = 7.2, 7.747  # y of the pumps' middle line, and of the inlet pipe behind them
ELBOW_CORNER = Vector((0.0230, 0, -0.0883))  # where the two middle lines of blue_elbow cross; its zero in JOINED


def row_outlet():
    """From each pump up through a valve, at another height each time, into one pipe that goes west through the wall."""
    a, b, c = (x - 0.575 for x in PUMPS)  # the pumps' outlets, at z = 0.927
    return [('blue_valve_body', a, ROW, 1.116), ('blue_straight_100cm', a, ROW, 1.8045),
            ('blue_valve_body', b, ROW, 1.366), ('blue_straight_75cm', b, ROW, 1.9295),
            ('blue_valve_body', c, ROW, 1.666, 0, 0, 35), ('blue_straight_31cm', c, ROW, 2.011),
            ('blue_tee', a, ROW, 2.508, 0, 90, 0), ('blue_tee', b, ROW, 2.508, 0, 90, 0),
            ('blue_elbow', c, ROW, 2.508, 180, 0, 0), ('blue_straight_195cm', -1.231, ROW, 2.508, 0, 90, 0),
            ('blue_straight_214cm', 1.175, ROW, 2.508, 0, 90, 0), ('blue_straight_200cm', 3.6045, ROW, 2.508, 0, 90, 0)]


CHECK_VALVE = 'blue_big_check_valve'  # made by fittings.check_valve()


def row_big():
    """A thicker pipe behind the other one: through the west wall, along the row, down into the floor after pump 3."""
    y, z, x = 7.45, 2.15, 6.62  # x: where it turns down
    along = [('blue_big_straight_285cm', x - 0.3996 - 2.807 * (k + 0.5), y, z, 0, 90, 0) for k in range(3)]
    return along + [('blue_big_elbow', x, y, z, 180, 0, 0), ('blue_big_valve_body', x, y, 1.484), ('blue_big_straight_125cm@0.8800', x, y, 0.440),
                    (CHECK_VALVE, x, y, 1.064, 0, 0, -20)]


def row_inlet():
    """From the west wall to pump 1, and behind the pumps along the wall to pump 2 and 3."""
    z = 0.62  # height of the pumps' inlets
    return [('blue_big_valve_body', -0.475, ROW, z, 0, -90, 0), ('blue_big_valve_body', 2.025, ROW, z, -90, 0, -90),
            ('blue_big_valve_body', 4.525, ROW, z, 0, -90, 0),
            ('blue_tee', -0.891, ROW, z, 90, 0, 90), ('blue_straight_114cm', -1.639, ROW, z, 0, 90, 0),
            ('blue_elbow', -0.891, WALL_LINE, z, -90, 0, 180), ('blue_straight_186cm', 0.359, WALL_LINE, z, 0, 90, 0),
            ('blue_tee', 1.468, WALL_LINE, z, 90, 0, -90), ('blue_elbow', 1.468, ROW, z, 90, 0, 180),
            ('blue_straight_214cm', 2.718, WALL_LINE, z, 0, 90, 0),
            ('blue_tee', 3.968, WALL_LINE, z, 90, 0, -90), ('blue_elbow', 3.968, ROW, z, 90, 0, 180)]


def row_posts():
    """Light grey posts: short ones under the inlet pipes, tall ones under the thick pipe."""
    short = [(-1.5, ROW), (1.66, ROW), (4.16, ROW), (0.3, WALL_LINE), (2.8, WALL_LINE)]
    return [part for x, y in short for part in (('pipe_pvc_to_thin', x, y, 0), ('pipe_pvc_thin_60cm', x, y, -0.052, 0, -90, 0))] \
        + [part for x in (-1.5, 1.78, 4.3) for part in (('pipe_pvc_to_thin', x, 7.45, 0), ('pipe_pvc_thin_200cm', x, 7.45, 0.05, 0, -90, 0))]


def row_hangers():
    """Rings around the pipe above, for the rods to the ceiling."""
    return [('pipe_hanger', x, ROW, 2.653, 90, 0, 90) for x in (-1.85, -0.75, 0.6, 1.8, 3.1, 4.3)]


def pump_cables():
    """Cable pipe from the ceiling to the electrical box and on to the motor. Zero: on the wall and floor, at the pump's x."""
    return [('cable_straight_long', 0.26, 0, z, 0, 0, -90) for z in (1.5, 2.46, 3.42)] \
        + [('cable_corner_towards', 0.26, 0, 1.019, 180, 0, -90)] \
        + [('cable_10cm', 0.244, -0.165 - 0.16 * k, 0.88, 90, 0, 0) for k in range(4)]


def wall_cables():
    """Two cable pipes along the whole north wall, one above the other. Zero: on the wall, as pump_cables, at x = 0."""
    starts = [-2.2 + 0.96 * k for k in range(12)] + [9.8 - 0.972]
    return [('cable_straight_long', x, 0, z, -90, 0, -90) for z in (2.05, 2.13) for x in starts]


X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))


def turned(x=None, y=None, z=None):
    """The turn in degrees that points two of a piece's own axes in these directions of the room."""
    x, y, z = (y.cross(z) if x is None else x), (z.cross(x) if y is None else y), (x.cross(y) if z is None else z)
    assert abs(x.dot(y)) + abs(y.dot(z)) + abs(z.dot(x)) < 1e-6
    return [math.degrees(a) for a in Matrix((x, y, z)).transposed().to_euler()]


# The pipe island in the middle of the room, 4.2 x 1.5 m, as in data/reference/B_blue/blue_tanks_side.jpg: four pipes
# above each other come out of a standing pipe at its west end and run east in front of the generator.
ISLAND_X, ISLAND_Y = 1.33, 2.55  # x of the standing pipe; y of the four pipes
LEG_A, LEG_B = 0.3197, 0.3425  # m from the corner of blue_elbow to its flange at -x, and to its flange at +z
TEE, HALF_TEE, HALF_VALVE = 0.2051, 0.1788, 0.1894  # m from the middle of blue_tee to its side flange, to its ends; half a valve
LEVEL = [LEG_B, LEG_B + 2 * HALF_TEE, LEG_B + 4 * HALF_TEE + 2 * HALF_VALVE, LEG_B + 6 * HALF_TEE + 2 * HALF_VALVE]
STAND_Y = ISLAND_Y + LEG_A + TEE  # y of the standing pipe
OVERHEAD = 2.95  # m, height of the two pipes that leave the island: under the air duct, above the pump pipes
SHORT_PIPE = (3.4, 3.95)  # x: this part of the highest pipe is a model of its own, so it can go missing


def elbow(corner, a, b):
    """A flanged bend with its corner here. Its short side goes towards a, its long side towards b."""
    return ('blue_elbow', *corner, *turned(x=-a, z=b))


def between(start, end):
    """Straight flanged pipe from start to end, in equal pieces of at most 2.2 m."""
    start, end = Vector(start), Vector(end)
    way = end - start
    n = math.ceil(way.length / 2.2)
    side = Y if abs(way.normalized().y) < 0.5 else X
    return [(f'blue_straight_195cm@{way.length / n:.4f}', *(start + way * (k + 0.5) / n), *turned(z=way.normalized(), y=side))
            for k in range(n)]


def island_pipes():
    x0, y0 = ISLAND_X, ISLAND_Y
    first = x0 + LEG_B  # where the straight parts begin
    parts = [('blue_valve_body', x0, STAND_Y, LEVEL[1] + HALF_TEE + HALF_VALVE, 0, 0, -90),
             ('blue_valve_body', x0, STAND_Y, LEVEL[3] + HALF_TEE + HALF_VALVE, 0, 0, 0)]
    for z in LEVEL:
        parts += [('blue_tee', x0, STAND_Y, z, *turned(x=-Y, z=Z)), elbow((x0, y0, z), Y, X)]
    # The lowest goes into the floor, the second along the east side into the floor, the third into the
    # generator from above, the highest up to the ceiling.
    # Right after the bends a short standing pipe joins the second and the third, and the second has one more valve.
    link, after = first + HALF_TEE, first + 2 * HALF_TEE
    parts += [('blue_tee', link, y0, LEVEL[1], *turned(x=Z, z=X)), ('blue_tee', link, y0, LEVEL[2], *turned(x=-Z, z=X)),
              ('blue_valve_body', after + HALF_VALVE, y0, LEVEL[1], 0, 90, 0)]
    parts += between((link, y0, LEVEL[1] + TEE), (link, y0, LEVEL[2] - TEE))
    for z, start, valve, end in ((LEVEL[0], first, 2.85, 5.0), (LEVEL[1], after + 2 * HALF_VALVE, 3.75, 5.25), (LEVEL[2], after, 2.75, 3.4)):
        parts += between((start, y0, z), (valve - HALF_VALVE, y0, z)) + between((valve + HALF_VALVE, y0, z), (end - LEG_A, y0, z)) \
            + [('blue_valve_body', valve, y0, z, 0, 90, 0)]
    parts += between((first, y0, LEVEL[3]), (SHORT_PIPE[0], y0, LEVEL[3])) \
        + between((SHORT_PIPE[1], y0, LEVEL[3]), (5.25 - LEG_A, y0, LEVEL[3]))
    parts += [elbow((5.0, y0, LEVEL[0]), -X, -Z), elbow((5.25, y0, LEVEL[1]), -X, Y), elbow((3.4, y0, LEVEL[2]), -X, Y),
              elbow((5.25, y0, LEVEL[3]), -X, Z)]
    parts += between((5.25, y0 + LEG_B, LEVEL[1]), (5.25, 3.45 - LEG_A, LEVEL[1])) + [elbow((5.25, 3.45, LEVEL[1]), -Y, -Z)] \
        + between((5.25, 3.45, LEVEL[1] - LEG_B), (5.25, 3.45, 0))
    return parts + [elbow((3.4, y0 + LEG_B + LEG_A, LEVEL[2]), -Y, -Z)] \
        + between((3.4, y0 + LEG_B + LEG_A, LEVEL[2] - LEG_B), (3.4, y0 + LEG_B + LEG_A, 0.83))


def island_north():
    """From the top of the standing pipe up, and under the ceiling through the north wall."""
    top = LEVEL[3] + HALF_TEE + 2 * HALF_VALVE
    return between((ISLAND_X, STAND_Y, top), (ISLAND_X, STAND_Y, OVERHEAD - LEG_B)) \
        + [elbow((ISLAND_X, STAND_Y, OVERHEAD), Y, -Z)] + between((ISLAND_X, STAND_Y + LEG_A, OVERHEAD), (ISLAND_X, 8.05, OVERHEAD))


def island_south():
    """From the highest of the four pipes up, and under the ceiling through the south wall."""
    x = 5.25
    return between((x, ISLAND_Y, LEVEL[3] + LEG_B), (x, ISLAND_Y, OVERHEAD - LEG_B)) \
        + [elbow((x, ISLAND_Y, OVERHEAD), -Y, -Z)] + between((x, ISLAND_Y - LEG_A, OVERHEAD), (x, -2.05, OVERHEAD))


def island_hangers():
    """Rings around the overhead pipes, for the rods to the ceiling."""
    return [('pipe_hanger', x, y, OVERHEAD + 0.145, *turned(y=Z, z=Y))
            for x, ys in ((ISLAND_X, (4.1, 5.7, 7.35)), (5.25, (1.2, -1.2))) for y in ys]


def wall_line(kind, corners, wall, valve=None):
    """A pipe of 10 cm along a wall, with bends at the corners and a holder about every 1.3 m.

    kind: metal or pvc. wall: direction towards the wall, 10 cm away. The parts between two corners must be 0.4 m and
    a number of times 0.2 m long. The first and last part may reach into a wall, the floor or the roof.
    valve: (part, metres from its corner) leaves 0.5 m free for a pipe_metal_valve_large.
    """
    corners = [Vector(c) for c in corners]
    ways = [(b - a).normalized() for a, b in zip(corners, corners[1:])]
    parts = [(f'pipe_{kind}_turn_long', *(corner - 0.2 * into), *turned(z=into, x=out))
             for corner, into, out in zip(corners[1:-1], ways, ways[1:])]
    last = len(ways) - 1
    for i, way in enumerate(ways):
        a, b = corners[i] + (0.2 * way if i else 0 * way), corners[i + 1] - (0.2 * way if i < last else 0 * way)
        if i == 0 and last:  # laid from the bend back to the wall or floor
            a, b, way = b, a, -way
        length = (b - a).length
        free = (valve[1], valve[1] + 0.5) if valve and valve[0] == i else (length, length)
        for start, end, exact in ((0, free[0], 0 < i < last or free[1] < length), (free[1], length, 0 < i < last)):
            while end - start > 0.01:
                left = end - start
                size = next((s for s in (2, 1, 0.6, 0.4, 0.2) if s <= left + 0.001), None if exact else 0.2)
                assert size, f'{left:.2f} m does not fit'
                parts.append((f'pipe_{kind}_{round(size * 100)}cm', *(a + way * start), *turned(z=way, y=wall)))
                start += size
        n = math.ceil(length / 1.3)
        for at in ((k + 0.5) * length / n for k in range(n)):
            if not free[0] - 0.05 < at < free[1] + 0.05:
                parts.append((f'pipe_{kind}_support', *(a + way * at + 0.1 * wall), *turned(z=way, y=wall)))
    return parts


# Along the west, south and east wall a dark pipe with a valve and a white one, as in data/reference/A_modern/
# pumps_and_pipes.jpg. The valves are models of their own in pump_room.sdf.
WALL_LINES = {
    'wall_pipe_west': wall_line('metal', [(-2.1, 1.4, 0), (-2.1, 1.4, 2.4), (-2.1, 6.0, 2.4), (-2.1, 6.0, 4)], -X, (0, 0.8)),
    'wall_pipe_west_white': wall_line('pvc', [(-2.1, 1.2, 0), (-2.1, 1.2, 2.6), (-2.1, 6.2, 2.6), (-2.1, 6.2, 4)], -X),
    'wall_pipe_south': wall_line('metal', [(6.8, -1.9, 0), (6.8, -1.9, 2.4), (0.2, -1.9, 2.4), (0.2, -1.9, 4)], -Y, (0, 0.8)),
    'wall_pipe_south_white': wall_line('pvc', [(-0.8, -1.9, 0), (-0.8, -1.9, 4)], -Y),
    'wall_pipe_east': wall_line('metal', [(9.7, 4.6, 0), (9.7, 4.6, 3.1), (9.7, -2, 3.1)], X, (0, 1.6)),
    'wall_pipe_east_white': wall_line('pvc', [(9.7, 4.4, 0), (9.7, 4.4, 2.92), (9.7, -2, 2.92)], X)}


def thin_run(size, corners, parts=()):
    """A thin pipe through these corners. parts: (piece, number of the straight part, metres from its start to the middle of the
    piece, direction of its handle or its branch). Every corner and every such piece takes 0.1 m of the download on both sides."""
    corners, leg = [Vector(c) for c in corners], 0.1 * THIN[size]
    ways = [(b - a).normalized() for a, b in zip(corners, corners[1:])]
    found = [(f'{size}_turn', *(corner - leg * into), *turned(z=into, x=out)) for corner, into, out in zip(corners[1:-1], ways, ways[1:])]
    for i, way in enumerate(ways):
        start, end = leg if i else 0, (corners[i + 1] - corners[i]).length - (leg if i < len(ways) - 1 else 0)
        for piece, _, at, side in sorted((p for p in parts if p[1] == i), key=lambda p: p[2]):
            middle = corners[i] + way * at
            zero, turn = {'tee': (middle + leg * side, dict(z=-side, x=way)), 'tap_red': (middle, dict(z=way, y=-side)),
                          'tap_lever': (middle - leg * way, dict(z=way, y=-side))}[piece]
            found.append((f'{size}_{piece}', *zero, *turned(**turn)))
            found += straight_thin(size, corners[i] + way * start, way, at - leg - start)
            start = at + leg
        found += straight_thin(size, corners[i] + way * start, way, end - start)
    return found


def straight_thin(size, start, way, length):
    assert length > -1e-6, f'{size} pipe at {start}: {-length:.3f} m too short'
    if length < 1e-3:
        return []
    n = math.ceil(length / (1.3 * THIN[size]))
    nearest = min(THIN_LENGTHS, key=lambda cm: abs(math.log(cm / 100 * THIN[size] * n / length)))
    side = Z if abs(way.z) < 0.5 else X
    return [(f'{size}_straight_{nearest}@{length / n:.4f}', *(start + way * length * k / n), *turned(x=way, z=side)) for k in range(n)]


def foot_pipe(x, y, high=fittings.FOOT_HIGH):
    """The pipe of fittings.foot()."""
    return (f'foot_pipe@{high - 0.150:.4f}', x, y, 0.005, *turned(x=Z, z=X))


def pump_small_pipes():
    """Pipes of the two meters, the drain and the seal of pump 3. x from the middle of the pump; y and z in the room."""
    (ax, ay, az, *_), (bx, by, bz, *_) = fittings.METERS['pump_fittings']
    dx, dy = fittings.DRAIN
    return [('small_collar', ax, ROW, 0.681), *thin_run('small', [(ax, ROW, 0.69), (ax, ROW, az), (ax, ay, az)], [('tap_red', 0, 0.09, -Y)])] \
        + thin_run('small', [(-0.575, 7.155, 0.858), (-0.575, 7.06, 0.858), (bx, 7.06, 0.858), (bx, 7.06, bz), (bx, by, bz)],
                   [('tap_lever', 1, 0.115, -Y)]) \
        + thin_run('small', [(-0.60, 7.08, 0.50), (-0.60, dy, 0.50), (-0.60, dy, 0.305), (dx + 0.03, dy, 0.305), (dx + 0.03, dy, 0.022)],
                   [('tap_lever', 2, 0.30, -Y)]) + [('small_holder', -0.76, dy, 0.248, *turned(x=X, y=-Z))] \
        + thin_run('tiny', [(-0.50, 7.10, 0.735), (-0.50, 7.10, 0.835), (-0.30, 7.10, 0.835), (-0.30, ROW, 0.835), (-0.30, ROW, 0.70)],
                   [('tap_lever', 1, 0.10, -Y)]) \
        + [('tiny_plug', -0.69, ROW, 0.510)] \
        + [foot_pipe(*fittings.VALVE_FOOT)]


def pump_1_small_pipes():
    """Pump 1: a meter with a bend on the straight pipe from the west wall, one to the right of the outlet, a short drain into the
    floor in front, and the pipe of the seal low in front of the pump. x as in pump_small_pipes()."""
    (ax, ay, az, *_), (bx, by, bz, *_) = fittings.METERS['pump_1_fittings']
    return [('small_collar', -1.80, ROW, 0.681)] \
        + thin_run('small', [(-1.80, ROW, 0.69), (-1.80, ROW, 0.89), (ax, ROW, 0.89), (ax, ROW, az), (ax, ay, az)], [('tap_red', 0, 0.075, -Y)]) \
        + thin_run('small', [(-0.575, 7.155, 0.858), (-0.575, 7.05, 0.858), (bx, 7.05, 0.858), (bx, 7.05, bz), (bx, by, bz)],
                   [('tap_red', 1, 0.1225, -Y)]) \
        + thin_run('small', [(-0.60, 7.08, 0.50), (-0.60, 6.93, 0.50), (-0.60, 6.93, 0.34), (-0.32, 6.93, 0.34), (-0.32, 6.778, 0.34), (-0.32, 6.778, 0)],
                   [('tap_lever', 2, 0.14, -Y)]) \
        + thin_run('tiny', [(-0.50, 7.09, 0.735), (-0.50, 7.00, 0.735), (-0.30, 7.00, 0.735), (-0.30, ROW, 0.735), (-0.30, ROW, 0.70)]) \
        + [foot_pipe(*fittings.TEE_FOOT, 0.549)]


def pump_2_small_pipes():
    """Pump 2: a thin pipe from its outlet back to its inlet, with a tap and a meter, a longer drain with a red tap, the pipe of the
    seal without a tap, and the pipe of the pressure switch. x as in pump_small_pipes()."""
    (ax, ay, az, *_), = fittings.METERS['pump_2_fittings']
    sx, sy, sz = fittings.PRESSURE_SWITCH
    return thin_run('small', [(-0.63, ROW, 1.66), (ax, ROW, 1.66), (ax, ROW, 0.69)], [('tap_red', 1, 0.50, -Y), ('tee', 1, 1.66 - az, -Y)]) \
        + [('small_collar', ax, ROW, 0.681)] \
        + thin_run('small', [(-0.60, 7.08, 0.50), (-0.60, 6.93, 0.50), (-0.60, 6.93, 0.34), (-0.23, 6.93, 0.34), (-0.23, 6.778, 0.34), (-0.23, 6.778, 0)],
                   [('tap_red', 2, 0.20, -Y)]) \
        + thin_run('tiny', [(-0.575, 7.155, 0.858), (-0.575, sy, 0.858), (sx, sy, 0.858), (sx, sy, sz + 0.003)], [('tap_lever', 1, 0.09, Z)]) \
        + thin_run('tiny', [(-0.50, 7.10, 0.735), (-0.50, 7.10, 0.79), (-0.30, 7.10, 0.79), (-0.30, ROW, 0.79), (-0.30, ROW, 0.70)]) \
        + [foot_pipe(-0.975, ROW)]


def island_small_pipes():
    """Thin pipes at the pipe island, in room coordinates: cooling water for the generator between the thick pipes, a way around the
    lowest valve, a drain, a vent on top, three meters, and a drain of the generator."""
    y, z = fittings.COOLING
    (ax, ay, az, *_), (bx, by, bz, *_), (cx, cy, cz, *_) = fittings.METERS['island_fittings']
    front, level, top = ISLAND_Y - 0.06, LEVEL[0], LEVEL[3] + 0.06
    cooling = thin_run('small', [(1.90, y, z), (4.02, y, z), (4.02, 3.10, z), (3.58, 3.10, z), (3.58, 3.10, 0.76)],
                       [('tap_lever', 0, 0.20, -Y), ('tee', 0, bx - 1.90, Z), ('tap_red', 1, 0.275, X)]) \
        + thin_run('small', [(bx, y, z + 0.055), (bx, y, bz), (bx, by, bz)])
    around = thin_run('small', [(2.60, front, level), (2.60, 2.345, level), (2.60, 2.345, 0.545), (3.12, 2.345, 0.545), (3.12, 2.345, level), (3.12, front, level)],
                      [('tap_red', 2, 0.26, -Y)])
    drain = thin_run('small', [(4.56, ISLAND_Y, 0.28), (4.56, ISLAND_Y, 0.03)], [('tap_lever', 0, 0.11, -Y)])
    vent = thin_run('small', [(4.56, ISLAND_Y, top), (4.56, ISLAND_Y, top + 0.18), (4.56, 2.42, top + 0.18), (4.56, 2.42, top + 0.10)], [('tap_red', 0, 0.06, -Y)])
    west = thin_run('small', [(1.8513, front, z), (1.8513, ay, z), (1.8513, ay, az), (ax, ay, az)], [('tap_red', 1, 0.115, -Y)])
    north = thin_run('small', [(cx, 3.265, 1.02), (cx, 3.40, 1.02), (cx, 3.40, cz), (cx, cy, cz)], [('tap_red', 1, 0.115, Y)])
    oil = thin_run('small', [(2.30, 3.42, 0.28), (2.30, 3.862, 0.28), (2.30, 3.862, 0)], [('tap_lever', 0, 0.22, Z)])
    return cooling + around + drain + vent + west + north + oil + [foot_pipe(*place) for place in fittings.ISLAND_FEET]


def tank_small_pipes():
    """Thin pipes at the tanks and the compressor, in room coordinates: taps of the water level glass of tank 1, the drain of tank 2,
    the pipe of the meter behind the switch boxes, and the air pipe on the west wall with the taps of the compressor."""
    f = fittings
    (ax, ay, az, *_), (cx, cy, cz, *_) = f.METERS['tank_parts']
    side = Vector((math.sin(math.radians(f.LEVEL_ANGLE)), -math.cos(math.radians(f.LEVEL_ANGLE)), 0))
    glass = []
    for z, end in ((0.30, f.LEVEL_LOW), (1.70, f.LEVEL_HIGH)):
        glass += thin_run('tiny', [f.around(f.TANKS[0], f.LEVEL_ANGLE, 0.545, z), f.around(f.TANKS[0], f.LEVEL_ANGLE, f.LEVEL_OUT, z),
                                   f.around(f.TANKS[0], f.LEVEL_ANGLE, f.LEVEL_OUT, end)], [('tap_lever', 1, 0.10, side)])
    y = f.TANKS[1][1] - 0.12
    drain = thin_run('small', [(-1.10, y, 0.33), (-0.98, y, 0.33), (-0.98, y, 0.135)], [('tap_red', 1, 0.125, -Y)])  # to the side: the route is 0.9 m from here
    meter = thin_run('tiny', [(-1.27, ay, 0.60), (-1.215, ay, 0.60), (-1.215, ay, az), (ax, ay, az)])
    x, y = f.AIR
    air = thin_run('small', [(x, y, 2.37), (x, y, f.AIR_LOW)], [('tap_lever', 0, 1.20, X)]) \
        + [('small_holder_long', -2.2, y, h, *turned(x=Z, y=-X)) for h in (2.1, 1.45, 1.02)]
    out = thin_run('tiny', [(-1.45, cy, cz), (cx, cy, cz)]) + thin_run('tiny', [(-1.40, 3.33, 0.56), (-1.30, 3.33, 0.56)], [('tap_red', 0, 0.065, Z)])
    empty = thin_run('tiny', [(-1.58, 2.85, 0.37), (-1.58, 2.85, 0.22)], [('tap_lever', 0, 0.10, X)])
    overflow = [part for y in f.OVERFLOW for part in thin_run('small', [(-1.11, y, 1.07), (-1.11, y, f.BASE_TOP)])]
    return glass + drain + meter + air + out + empty + overflow


def pump_3_wall_pipes():
    """Clean water for the seal of pump 3: from the pipe under the ceiling down the wall and over to the pump, with a plug at its
    lowest point. And a tap for taking samples on the thick pipe. In room coordinates."""
    x, y, z = 5.08, 7.89, 0.90
    down = thin_run('small', [(x, 7.72, 3.60), (x, y, 3.60), (x, y, z - 0.055)], [('tap_red', 1, 2.28, -Y), ('tee', 1, 3.60 - z, -Y)])
    over = thin_run('small', [(x, y - 0.055, z), (x, 7.24, z), (x, 7.24, 0.70)], [('tap_lever', 0, 0.20, Z)])
    holders = [('small_holder_long', x, 8.0, h, *turned(x=Z, y=Y)) for h in (3.2, 2.4, 1.65, 1.08)]
    sample = thin_run('small', [(6.62, 7.37, 0.52), (6.62, 7.17, 0.52), (6.62, 7.17, 0.40)], [('tap_red', 0, 0.085, Z)])
    return down + [('small_plug', x, y, z - 0.055)] + over + holders + sample


def pump_3_socket():
    """A cable pipe from the two on the wall down to a socket with a lid, right of the switch box. Zero: as wall_cables."""
    x = 6.17
    return [('cable_straight_long', x, 0, 1.06), ('cable_plug_covered', x, 0, 1.07)]


# model: (mesh file, its pieces: model, x, y, z, turn x, turn y, turn z in degrees). One shape for each material,
# in the same file as the pieces, so no texture is loaded twice. A straight flanged piece with @ gets that length in m.
JOINED = {'pump_row_outlet': ('pipes_blue.glb', row_outlet()), 'pump_row_inlet': ('pipes_blue.glb', row_inlet()),
          'pump_row_big_pipe': ('pipes_blue.glb', row_big()),
          'pump_row_hangers': ('pipes_metal.glb', row_hangers()), 'pump_row_posts': ('pipes_pvc.glb', row_posts()),
          'pump_small_pipes': ('pipes_metal.glb', pump_small_pipes()),
          'pump_1_small_pipes': ('pipes_metal.glb', pump_1_small_pipes()), 'pump_2_small_pipes': ('pipes_metal.glb', pump_2_small_pipes()),
          'island_small_pipes': ('pipes_metal.glb', island_small_pipes()), 'pump_3_wall_pipes': ('pipes_metal.glb', pump_3_wall_pipes()),
          'tank_small_pipes': ('pipes_metal.glb', tank_small_pipes()),
          'pump_3_socket': ('cables.glb', pump_3_socket()), 'pump_cables': ('cables.glb', pump_cables()), 'wall_cables': ('cables.glb', wall_cables()),
          'island_pipes': ('pipes_blue.glb', island_pipes()), 'island_north': ('pipes_blue.glb', island_north()),
          'island_south': ('pipes_blue.glb', island_south()), 'island_hangers': ('pipes_metal.glb', island_hangers()),
          **{m: ('pipes_pvc.glb' if m.endswith('_white') else 'pipes_metal.glb', parts) for m, parts in WALL_LINES.items()}}
# Things put together from many pieces of one download, saved as one shape:
# model: (Poly Haven name, colour to paint it or None, [(piece, x, y, z, turn x, turn y, turn z in degrees)]).
FACTORY = 'modular_factory_facade'


def factory():
    """The building outside: front 18 m long, 3 floors, looks to -y; sides 6 m deep. Zero: front corner on the ground."""
    parts = [('wall_door_garage_centered_01', 6, 0, 0), ('door_garage_centered_01', 6, 0, 0)]
    for floor in range(3):
        for bay in range(2 if floor == 0 else 0, 6):
            parts += [(f'{part}_centered_large_01', 3 * bay + 3, 0, 3 * floor) for part in ('wall_window', 'window')]
        for k in range(2):
            parts += [('wall_standard_standard_01', 0, 3 * k, 3 * floor, 0, 0, -90),
                      ('wall_standard_standard_01', 18, 3 * k + 3, 3 * floor, 0, 0, 90)]
    for bay in range(6):
        parts += [('cornice01_standard_standard_01', 3 * bay + 3, 0, 3), ('crown_standard_standard_01', 3 * bay + 3, 0, 9)]
    for k in range(2):
        parts += [('crown_standard_standard_01', 0, 3 * k, 9, 0, 0, -90), ('crown_standard_standard_01', 18, 3 * k + 3, 9, 0, 0, 90)]
    return parts


def duct():
    """12 m of air duct along x, zero at its west end on the middle line, with 4 round outlets below."""
    d, c = 'modular_airduct_rectangular_01_', 'modular_airduct_circular_'
    parts = [(d + 'tripple_01', 1.8 * k, 0, 0, 0, 0, 90) for k in range(6)] + [(d + 'double_01', 10.8, 0, 0, 0, 0, 90)]
    return parts, [(c + 'fan', 1.5 + 3 * k, 0, -0.33, 90, 0, 0) for k in range(4)]


def ceiling_pipes():
    """All pipes under the ceiling as one shape, which draws much faster than 34 models. In world coordinates."""
    parts = []
    for k in range(6):  # from the west wall to the east wall
        x = -2.2 + 2 * k
        parts += [('pipe_200cm_metal', x, 7.72, 3.62, 0, 90, 0), ('pipe_200cm_pvc', x, 2.2, 3.58, 0, 90, 0),
                  ('pipe_thin_200cm_metal', x, 2.02, 3.56), ('pipe_thin_200cm_pvc', x, 1.88, 3.56)]
    return parts + [('pipe_thin_200cm_metal', x, -2 + 2 * k, 3.775, 0, 0, 90) for x in (3.1, 7.1) for k in range(5)]


ASSEMBLIES = {
    'ceiling_pipes': ('modular_pipes', None, ceiling_pipes()),
    'factory': (FACTORY, None, factory()),
    'window_steel': (FACTORY, None, [('window_centered_large_01', 0, 0, 0)]),
    'door_steel': (FACTORY, None, [('door_centered_large_01', 0, 0, 0)]),
    'duct': ('modular_airduct_rectangular_01', (0.74, 0.74, 0.72), duct()[0]),
    'duct_outlets': ('modular_airduct_circular_01', (0.80, 0.80, 0.78), duct()[1]),
    # Parts of a pump that can go missing. Same zero as the pump. The first goes around the turning shaft between
    # pump and motor, the second closes the back of the motor.
    'pump_cover': ('modular_airduct_circular_01', (0.80, 0.55, 0.05),
                   [('modular_airduct_circular_smooth_single', 0, 0, 0)]),
    'pump_fan_cover': ('modular_airduct_circular_01', (0.13, 0.31, 0.38), [('modular_airduct_circular_fan', 0, 0, 0)]),
}
RESIZE = {'pump_cover': ((0.68, 0.80, 0.68), (0, 0.13, 0.37)),  # model: (scale, new place of its zero)
          'pump_fan_cover': ((0.52, 0.30, 0.52), (0, -0.703, 0.37))}
GLOW = {'factory': 0.35, 'duct': 0.3, 'duct_outlets': 0.2}  # sky light on the shaded front; light bounced off the floor
# Shapes that get 4 times as many triangles, so that they look round from close by. The thin pipes are too thin to see it.
ROUND = ('pump_row_inlet', 'pump_row_outlet', 'pump_row_big_pipe', 'pump_cover', 'pump_fan_cover', 'blue_valve', 'blue_big_valve', 'blue_straight_25cm',
         'blue_straight_55cm', 'island_pipes', 'island_north', 'island_south')
PAINT = (0.05, 0.40, 0.62)  # the blue of the pump, as a screen colour (0 to 1)
MACHINE_PAINT = (0.06, 0.40, 0.59)  # of the generator: a little duller than the pipes


def load(name, sharp=True):
    """Import a Poly Haven model into an empty scene. sharp: with 2K textures when they are downloaded."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    folder = SOURCE / 'polyhaven_2k' / name
    if not sharp or not folder.is_dir():
        folder = SOURCE / 'polyhaven' / name
    bpy.ops.import_scene.gltf(filepath=str(folder / f'{name}.gltf'))
    return [o for o in bpy.data.objects if o.type == 'MESH']


def bounds(o):
    points = [v.co for v in o.data.vertices]
    return (Vector([min(p[i] for p in points) for i in range(3)]),
            Vector([max(p[i] for p in points) for i in range(3)]))


def bake(o, matrix):
    """Put the place and turn of an object into its points."""
    o.data = o.data.copy()
    o.data.transform(matrix)
    o.parent = None
    o.matrix_world = Matrix()


def join(objects):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    if len(objects) > 1:
        bpy.ops.object.join()
    return bpy.context.view_layer.objects.active


def export(path, objects):
    path.parent.mkdir(parents=True, exist_ok=True)
    for o in objects:
        if o.name.startswith(ROUND) and len(o.data.polygons) < 16000:  # the piece with the round valve has enough
            rounder.rounder(o)
    bpy.ops.object.select_all(action='DESELECT')
    for o in objects:
        o.select_set(True)
    # Gazebo does not turn glTF files upright, so they are written with z up.
    bpy.ops.export_scene.gltf(filepath=str(path), use_selection=True, export_yup=False)


def write_model(name, visual, lo, hi, shape='box', description=''):
    """model.config and model.sdf, with a collision shape around the box lo..hi."""
    folder = MODELS / name
    folder.mkdir(parents=True, exist_ok=True)
    size, middle = hi - lo, (lo + hi) / 2
    turn = '0 0 0'
    if shape == 'cylinder':
        along = max(range(3), key=lambda i: size[i])
        turn = ['0 1.570796 0', '1.570796 0 0', '0 0 0'][along]
        radius = max(size[i] for i in range(3) if i != along) / 2
        geometry = f'<cylinder><radius>{radius:.4f}</radius><length>{size[along]:.4f}</length></cylinder>'
    else:
        geometry = f'<box><size>{size.x:.4f} {size.y:.4f} {size.z:.4f}</size></box>'
    (folder / 'model.config').write_text(f'''<?xml version="1.0"?>
<model>
  <name>{name}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>{description} Source and licence: CREDITS.md.</description>
</model>
''')
    (folder / 'model.sdf').write_text(f'''<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <collision name="collision">
        <pose>{middle.x:.4f} {middle.y:.4f} {middle.z:.4f} {turn}</pose>
        <geometry>{geometry}</geometry>
      </collision>
{visual}
    </link>
  </model>
</sdf>
''')
    print(f'MODEL {name}: {size.x:.2f} x {size.y:.2f} x {size.z:.2f} m')


def mesh_visual(uri, scale=1, pose='0 0 0 0 0 0', extra='', submesh='', name='visual'):
    scale = f'<scale>{scale} {scale} {scale}</scale>' if scale != 1 else ''
    submesh = f'<submesh><name>{submesh}</name></submesh>' if submesh else ''
    return f'''      <visual name="{name}">
        <pose>{pose}</pose>
        <geometry><mesh><uri>{uri}</uri>{scale}{submesh}</mesh></geometry>{extra}
      </visual>'''


# Things that stand there for years: (dust, wear) for dirt.used_thing(), 1 is usual. Only their pictures change: many are test faults or
# loose (config/faults.yaml, config/runs.yaml). Hand tools, drill, hose, broom and extinguisher are in use, so they stay clean.
USED = {'compressor': (1.0, 0.3), 'barrel_red': (1.3, 0.7), 'barrel_blue_steel': (1.3, 0.8), 'propane_tank': (0.9, 0.8), 'utility_box_blue': (1.2, 0.8),
        'utility_box_green': (1.2, 0.8), 'power_box': (1.0, 0.5), 'power_box_closed': (1.0, 0.5), 'rack': (1.1, 1.0), 'tool_cart': (0.6, 1.0),
        'tool_chest': (1.1, 1.0), 'toolbox': (0.9, 1.0), 'jerrycan_metal': (0.9, 0.9), 'jerrycan_plastic': (0.8, 0.3)}


def make_used(name, objects):
    """Paint dust and worn edges into the model's own pictures."""
    import numpy as np
    dust, wear = USED[name]
    photo, painted = rust_photo(), 0
    for material in list(bpy.data.materials):
        images = [n.image for n in material.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image] if material.node_tree else []
        colour_of, shine_of = (next((i for i in images if kind in i.name), None) for kind in ('_diff', '_rough'))
        if not colour_of or not shine_of:  # the glass of the compressor
            continue
        painted += 1
        colour, other = pixels_of(colour_of), pixels_of(shine_of)
        places = places_of(objects, len(colour), material=material.name, low_last=True)
        colour[..., :3], other[..., 1], other[..., 2] = dirt.used_thing(colour[..., :3], other[..., 1], other[..., 2], places, photo, dust, wear)
        for image, pixels in ((colour_of, colour), (shine_of, other)):
            repaint(image, image.name.split('.')[0].split('-')[0], np.clip(pixels, 0, 1).astype(np.float32))
    assert painted, f'{name}: no pictures found to paint'


def poly_haven(name):
    source, shape, lay = OBJECTS[name]
    objects = load(source)
    for o in objects:
        shut = Matrix.Rotation(math.radians(111.5), 4, 'Z') if name == 'power_box_closed' and o.name.endswith('_door') else Matrix()
        bake(o, o.matrix_world @ shut)  # the door's zero is on its hinge
    o = join(objects)
    if lay:
        bake(o, Matrix.Rotation(math.pi / 2, 4, lay))
    lo, hi = bounds(o)
    bake(o, Matrix.Translation((-(lo.x + hi.x) / 2, -(lo.y + hi.y) / 2, -lo.z)))
    o.name = o.data.name = name
    if name in USED:
        make_used(name, [o])
    export(MODELS / name / 'meshes' / f'{name}.glb', [o])
    write_model(name, mesh_visual(f'meshes/{name}.glb'), *bounds(o), shape, f'Poly Haven "{source}".')


def fuel(name):
    file, scale, lo, hi = FUEL[name]
    source = SOURCE / 'fuel' / file
    target = MODELS / name
    if name == 'generator':  # its file is z-up already, so Blender's own turn is undone
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(source))
        back = Matrix.Rotation(-math.pi / 2, 4, 'X')
        parts = [o for o in bpy.data.objects if o.type == 'MESH']
        for o in parts:
            bake(o, back @ o.matrix_world)
        points = [v.co for o in parts for v in o.data.vertices]
        lo = [min(p[i] for p in points) for i in range(3)]
        hi = [max(p[i] for p in points) for i in range(3)]
    lo, hi = Vector(lo) * scale, Vector(hi) * scale
    shift = Vector((-(lo.x + hi.x) / 2, -(lo.y + hi.y) / 2, -lo.z))
    if name == 'pump':
        import numpy as np
        bpy.ops.wm.read_factory_settings(use_empty=True)
        o = rounder.curved_object(name, *(np.array(values)[numbers].reshape(-1, 3, len(values[0])) for numbers, values in panels.read_dae(source)))
        o.data.materials.append(bpy.data.materials.new(name))
        export(target / 'meshes/pump.glb', [o])
        uri = 'meshes/pump.glb'
    elif source.suffix == '.dae':  # the pictures go next to the mesh, the first place where Gazebo looks
        (target / 'meshes').mkdir(parents=True, exist_ok=True)
        shutil.copy(source, target / 'meshes')
        for picture in (source.parent.parent / 'materials/textures').iterdir():
            shutil.copy(picture, target / 'meshes')
        if name == 'console':
            paint_console(target / 'meshes/console.png')
        uri = f'meshes/{source.name}'
    else:
        paint_machine(parts, lo / scale, scale)
        export(target / 'meshes/generator.glb', parts)
        uri = 'meshes/generator.glb'
    extra = ''
    if name == 'pump':
        extra = pbr('pump')
        paint_pump(source, target / 'meshes')
    pose = f'{shift.x:.4f} {shift.y:.4f} {shift.z:.4f} 0 0 0'
    visual = mesh_visual(uri, scale, pose, extra)
    if name == 'valve':  # its colour picture has 16 bits per colour, which Gazebo shows far too pale
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', source.parent.parent / 'materials/textures/Valve.png',
                        '-pix_fmt', 'rgb24', target / 'meshes/Valve.png'], check=True)
        mesh = target / 'meshes/Valve.dae'
        mesh.write_text(mesh.read_text().replace('../materials/textures/', ''))
    if name == 'console':  # its back wall is a plain box in the download too
        visual += f'''
      <visual name="back">
        <pose>{shift.x:.4f} {0.29388 * scale + shift.y:.4f} {1.3011 * scale:.4f} 0 0 0</pose>
        <geometry><box><size>{1.78 * scale} {0.05 * scale} {2.6022 * scale}</size></box></geometry>
        <material><ambient>0.1 0.1 0.1 1</ambient><diffuse>0.1 0.1 0.1 1</diffuse></material>
      </visual>'''
    write_model(name, visual, lo + shift, hi + shift, 'box', f'Gazebo Fuel "{file.split("/")[0]}", scale {scale}.')


def paint_console(path):
    """The download has empty screens that shine, and bright blue lamps. Now: dark screens with a few lines, dark covers, and duller white
    parts. One half of the picture is used for both sides of the console, so there is nothing to read on it."""
    import numpy as np
    image = bpy.data.images.load(str(path))
    p = pixels_of(image)[::-1, :, :3].copy()  # row 0 is the top now
    light = p.mean(axis=2, keepdims=True)
    p = np.where(light > 0.55, 0.55 + 0.45 * (light - 0.55), light) * np.array([0.98, 1.0, 0.99]) * 0.35 + 0.65 * np.minimum(p, 0.72)
    rng = np.random.default_rng(306)
    # left, top, right, bottom of the glass; kind: how it is filled
    for x0, y0, x1, y1, kind in ((219, 70, 275, 164, 'bars'), (962, 377, 1024, 436, 'lines'), (859, 935, 952, 1024, 'plan')):
        glass = np.ones((y1 - y0, x1 - x0, 3)) * np.array([0.035, 0.055, 0.075])
        high, wide = glass.shape[:2]
        glass[:max(high // 10, 4)] = (0.10, 0.17, 0.24)
        if kind == 'bars':
            for k in range(5):
                top = int(high * rng.uniform(0.3, 0.75))
                glass[top:high - 8, 6 + k * 10:12 + k * 10] = (0.16, 0.50, 0.36) if k != 3 else (0.65, 0.45, 0.10)
        elif kind == 'lines':
            for k, colour in enumerate(((0.2, 0.55, 0.65), (0.55, 0.55, 0.25))):
                line = high * (0.45 + 0.25 * k) + np.cumsum(rng.normal(0, 0.9, wide))
                for x in range(wide):
                    y = int(np.clip(line[x], 8, high - 3))
                    glass[y:y + 2, x] = colour
        else:
            for y in (0.30, 0.62):
                glass[int(y * high):int(y * high) + 3, 8:] = (0.12, 0.38, 0.60)
            for x in (22, 48, 74):
                glass[int(0.30 * high):int(0.62 * high), x:x + 2] = (0.12, 0.38, 0.60)
                glass[int(0.42 * high):int(0.42 * high) + 9, x - 4:x + 6] = (0.18, 0.55, 0.30)
        p[y0:y1, x0:x1] = glass
    grain = rng.normal(0, 0.012, p.shape[:2])[..., None]
    for x0, y0, x1, y1 in ((555, 432, 675, 512), (678, 432, 762, 512), (792, 676, 866, 756), (868, 676, 988, 756)):  # lamps, with their glow
        lamp = p[y0:y1, x0:x1]
        bright = np.clip((lamp.max(axis=2, keepdims=True) - 0.30) / 0.25, 0, 1)
        p[y0:y1, x0:x1] = lamp * (1 - bright) + bright * (np.array([0.19, 0.205, 0.21]) + grain[y0:y1, x0:x1])
    save_picture(path, p[::-1])


def pixels_of(image):
    """The pixels as rows x columns x 4, 0 to 1, as on the screen. Row 0 is the bottom."""
    import numpy as np
    pixels = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(pixels)
    return pixels.reshape(image.size[1], image.size[0], 4)


def places_of(objects, size, zero=(0, 0, 0), scale=1, material=None, low_last=False):
    """Where on these objects each pixel of their picture lies. material: only its faces. low_last: when two faces share a place in the
    picture, the one that looks down counts, so that no dust lies below a thing."""
    import numpy as np
    triangles, uvs = [], []
    for o in objects:
        mesh, layer = o.data, o.data.uv_layers.active.data
        mesh.calc_loop_triangles()
        for t in mesh.loop_triangles:
            if material is None or mesh.materials[t.material_index].name == material:
                triangles.append([mesh.vertices[v].co for v in t.vertices])
                uvs.append([layer[i].uv for i in t.loops])
    triangles, uvs = np.array(triangles, np.float32), np.array(uvs, np.float32)
    if low_last:
        across = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        order = np.argsort(-across[:, 2] / np.maximum(np.linalg.norm(across, axis=1), 1e-12), kind='stable')
        triangles, uvs = triangles[order], uvs[order]
    return dirt.Places((triangles - np.array(zero, np.float32)) * scale, uvs, size)


def save_picture(path, pixels):
    """pixels: rows x columns x 3 (or a grey picture without the last), 0 to 1."""
    import numpy as np
    pixels = np.dstack([pixels] * 3) if pixels.ndim == 2 else pixels
    image = bpy.data.images.new(path.stem, pixels.shape[1], pixels.shape[0])
    image.pixels.foreach_set(np.dstack([np.clip(pixels, 0, 1), np.ones(pixels.shape[:2])]).astype(np.float32).ravel())
    image.filepath_raw, image.file_format = str(path), 'JPEG' if path.suffix == '.jpg' else 'PNG'
    image.save(quality=95)


def rust_photo():
    return dirt.RustPhoto(*(pixels_of(bpy.data.images.load(str(SOURCE / f'textures/{name}/color.jpg')))[..., :3]
                            for name in ('rusty_metal_02', 'rust_coarse_01')))


def paint_pump(source, folder):
    """The pumps in data/reference/B_blue are a darker, greener blue than their pipes, and dull. Then dust, rust and oil."""
    import numpy as np
    bpy.ops.wm.read_factory_settings(use_empty=True)
    size = 2048  # twice the download, so that the rust stays sharp
    places = places_of([panels.load_dae(source, 'pump')], size)
    colour, rough, metal, bumps = (dirt.resized(pixels_of(bpy.data.images.load(str(source.parent.parent / f'materials/textures/pump_{kind}.png')))[..., :3], size, size)
                            for kind in ('albedo', 'roughness', 'metallic', 'normal'))
    colour, rough, metal, height = dirt.pump(colour * np.array([0.92, 0.86, 0.82]), rough[..., 0] * 0.6 + 90 / 255, metal[..., 0], places, rust_photo())
    for kind, pixels in (('albedo', colour), ('roughness', rough[::2, ::2]), ('metallic', metal[::2, ::2]), ('normal', dirt.with_bumps(bumps, height, places))):
        save_picture(folder / f'pump_{kind}.png', pixels)


def all_fittings():
    """The sets of fittings.py, each one shape. They share one set of pictures, in the folder of the first."""
    import numpy as np
    first, size = 'pump_fittings', 2048
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sets = {}
    for n, name in enumerate(fittings.SETS):
        objects = []
        for look, o in fittings.shapes(name):
            o.data.materials.clear()
            o.data.materials.append(bpy.data.materials.get(look) or bpy.data.materials.new(look))
            objects.append(o)
        sets[name] = join(objects)
        sets[name].name = sets[name].data.name = name
        bake(sets[name], sets[name].matrix_world)
        sets[name].data.transform(Matrix.Translation((20 * n, 0, 0)))  # apart, or the dirt of one would see the corners of another
    fittings.flat_pictures(list(sets.values()))
    places = places_of(sets.values(), size)
    colour, rough, metal, much = np.zeros((size, size, 3), np.float32), *(np.zeros((size, size), np.float32) for _ in range(3))
    for look, values in fittings.LOOKS.items():
        here = places_of(sets.values(), size, material=look).used
        for picture, value in zip((colour, rough, metal, much), values):
            picture[here] = value
    colour, rough, metal, height = dirt.fittings(colour, rough, metal, much, places, rust_photo())
    flat = np.broadcast_to(np.array([0.5, 0.5, 1], np.float32), (size, size, 3))
    folder = MODELS / first / 'meshes'
    folder.mkdir(parents=True, exist_ok=True)
    for kind, pixels in (('albedo', colour), ('roughness', rough[::2, ::2]), ('metallic', metal[::2, ::2]), ('normal', dirt.with_bumps(flat, height, places))):
        save_picture(folder / f'{first}_{kind}.png', pixels)
    for n, (name, o) in enumerate(sets.items()):
        o.data.transform(Matrix.Translation((-20 * n, 0, 0)))
        o.data.materials.clear()  # the model file names the pictures
        o.data.materials.append(bpy.data.materials.new(name))
        export(MODELS / name / 'meshes' / f'{name}.glb', [o])
        look = pbr(first) if name == first else pbr(first).replace('meshes/', f'model://ros2_car_description/models/{first}/meshes/')
        write_model(name, mesh_visual(f'meshes/{name}.glb', extra=look), *bounds(o), 'box', 'Made by scripts/fittings.py, with downloaded parts.')
    floor_grid(sets[first])


def floor_grid(fittings_shape):
    """The drain of pump_fittings alone, zero in its middle, for other places in the floor. It uses the same pictures."""
    import bmesh
    name, (x, y) = 'floor_grid', fittings.DRAIN
    reach = fittings.DRAIN_WIDE / 2 + 0.01
    mesh = bmesh.new()
    mesh.from_mesh(fittings_shape.data)
    away = [v for v in mesh.verts if max(abs(v.co.x - x), abs(v.co.y - y)) > reach or v.co.z > 0.02]
    bmesh.ops.delete(mesh, geom=away, context='VERTS')
    bmesh.ops.translate(mesh, verts=mesh.verts, vec=(-x, -y, 0))
    o = bpy.data.objects.new(name, bpy.data.meshes.new(name))
    mesh.to_mesh(o.data)
    mesh.free()
    bpy.context.collection.objects.link(o)
    o.data.materials.append(bpy.data.materials.new(name))
    folder = MODELS / name / 'meshes'
    folder.mkdir(parents=True, exist_ok=True)
    export(folder / f'{name}.glb', [o])
    look = pbr('pump_fittings').replace('meshes/', 'model://ros2_car_description/models/pump_fittings/meshes/')
    write_model(name, mesh_visual(f'meshes/{name}.glb', extra=look), *bounds(o), 'box', 'The drain of pump_fittings, made by scripts/fittings.py from a downloaded part.')


def pbr(name):
    """The material of a model with its own pictures <name>_<kind>.png."""
    maps = ''.join(f'\n            <{tag}_map>meshes/{name}_{file}.png</{tag}_map>' for tag, file in
                   (('albedo', 'albedo'), ('normal', 'normal'), ('roughness', 'roughness'), ('metalness', 'metallic')))
    return f'''
        <material>
          <diffuse>1 1 1 1</diffuse><specular>1 1 1 1</specular>
          <pbr><metal>{maps}
          </metal></pbr>
        </material>'''


def repaint(image, name, pixels):
    """Use these pixels, saved as a new picture, wherever the loaded model uses this image."""
    new = bpy.data.images.new(name, *image.size)
    new.colorspace_settings.name = image.colorspace_settings.name
    new.pixels.foreach_set(pixels.ravel())
    new.filepath_raw, new.file_format = f'{tempfile.mkdtemp()}/{name}.jpg', 'JPEG'
    new.save(quality=95)
    for material in bpy.data.materials:
        for node in material.node_tree.nodes if material.node_tree else ():
            if node.type == 'TEX_IMAGE' and node.image == image:
                node.image = bpy.data.images.load(new.filepath_raw, check_existing=True)
                node.image.colorspace_settings.name = image.colorspace_settings.name


def paint_plain(name, colour):
    """Paint over bare metal. A little of the dirt stays visible."""
    import numpy as np
    for image in list(bpy.data.images):
        kind = 'diff' if '_diff' in image.name else 'arm' if '_arm' in image.name or '_rough' in image.name else None
        if kind is None or not image.size[0]:
            continue
        pixels = np.empty(len(image.pixels), np.float32)
        image.pixels.foreach_get(pixels)
        pixels = pixels.reshape(-1, 4)
        if kind == 'diff':
            light = pixels[:, :3].mean(axis=1, keepdims=True)
            pixels[:, :3] = np.clip(np.array(colour) * np.clip(light / np.median(light), 0.3, 1.6) ** 0.3, 0, 1)
            if name.startswith('pump_'):  # within reach of oil and dirty hands
                wide, high = image.size
                up, across = (a / wide * 0.6 for a in np.divmod(np.arange(wide * high), wide))
                grow, rusty = rust_photo().at(across, up)
                much = 0.10 + 0.07 * dirt.noise(np.stack([across, up, 0 * up], axis=-1), 0.06, 51)
                pixels[:, :3] = pixels[:, :3] + 0.8 * dirt.specks(much, grow)[:, None] * (rusty - pixels[:, :3])
        else:
            pixels[:, 1], pixels[:, 2] = 0.55, 0
        repaint(image, f'{name}_{image.name.split(".")[0]}', pixels)


def paint_machine(parts, lo, scale):
    """Dark blue paint over the rusty green and yellow of the generator, then dust and rust. Its lines stay visible."""
    import numpy as np
    photo = rust_photo()
    for material in list(bpy.data.materials):
        images = [n.image for n in material.node_tree.nodes if n.type == 'TEX_IMAGE'] if material.node_tree else []
        albedo = next((i for i in images if 'Albedo' in i.name), None)
        shine = next((i for i in images if 'Roughness' in i.name), None)
        if not albedo:
            continue
        colour, other = pixels_of(albedo), pixels_of(shine)
        light = colour[..., :3].max(axis=2, keepdims=True)
        shade = np.clip(light / np.median(light), 0.25, 1.5) ** 0.4
        colour[..., :3] = 0.88 * np.array(MACHINE_PAINT) * shade + 0.12 * colour[..., :3]
        places = places_of(parts, len(colour), lo, scale, material.name)
        colour[..., :3], other[..., 1] = dirt.generator(np.clip(colour[..., :3], 0, 1), np.clip(0.3 + 0.4 * other[..., 1], 0, 1), places, photo)
        other[..., 2] = 0  # paint is no bare metal
        for image, pixels in ((albedo, colour), (shine, other)):
            repaint(image, image.name.split('.')[0].split('-')[0], pixels)


def paint_blue():
    """Give the loaded flanged pipes the blue of the pump. The brown dirt of the download, around bolts and behind flanges,
    becomes rust. Then make the material of the straight pipes, with its own picture from dirt.py."""
    import numpy as np
    first = {}  # the pictures of the group with the straight pipes
    for image in list(bpy.data.images):
        kind = 'diff' if '_diff' in image.name else 'arm' if '_rough' in image.name else None
        if '_group01_nor' in image.name:
            first['bumps'] = pixels_of(image)[..., :3]
        if kind is None or not image.size[0]:
            continue
        pixels = pixels_of(image)
        red, green, blue = (pixels[..., i].copy() for i in range(3))
        if kind == 'diff':
            light = (red + green + blue) / 3
            shade = np.clip(light / np.median(light), 0.4, 1.7)[..., None] ** 0.45
            wheel = red - blue > 0.3  # the wheels of the valves stay red
            dial = (red - blue > 0.04) & (light > 0.42)  # of the small gauge
            brown = np.clip((red - blue - 0.01) / 0.06, 0, 1) * ~wheel
            painted = np.clip(np.array(PAINT) * shade, 0, 1)
            rusty = np.array(dirt.RUST) / 255 * np.clip(0.55 + 0.45 * light / np.median(light), 0.5, 1.3)[..., None]
            much = (dirt.PIPE_DIRT['rust'] * brown)[..., None]
            if '_group01' in image.name:  # the straight pipes get their rust from dirt.py: the large patches in the middle stay faint
                first['diff'] = painted * (1 - 0.25 * much) + rusty * 0.25 * much
            pixels[..., :3] = np.where((wheel | dial)[..., None], pixels[..., :3], painted * (1 - much) + rusty * much)
        else:  # paint is no bare metal, and it shines a little
            pixels[..., 1] = np.clip(0.32 + (green - np.median(green)) * 0.6, 0.2, 0.9)
            pixels[..., 2] = 0
            if '_group01' in image.name:
                first['arm'] = pixels[..., 1:2]
        repaint(image, f"pipes_blue_{image.name.split('_group')[1][:2]}_{kind}", pixels)

    tube = bpy.data.materials['modular_industrial_pipes_01_group01'].copy()
    tube.name = TUBE_LOOK
    colour, rough, bumps = dirt.tubes(first['diff'], first['arm'], first['bumps'], rust_photo())
    shine = np.dstack([np.ones_like(rough), rough, np.zeros_like(rough)])[::2, ::2]
    for node in [n for n in tube.node_tree.nodes if n.type == 'TEX_IMAGE']:
        kind = 'colour' if '_diff' in node.image.name else 'bumps' if '_nor' in node.image.name else 'shine'
        path = pathlib.Path(tempfile.mkdtemp()) / f'pipes_blue_tube_{kind}.jpg'
        save_picture(path, {'colour': colour, 'bumps': bumps, 'shine': shine}[kind])
        space = node.image.colorspace_settings.name
        node.image = bpy.data.images.load(str(path))
        node.image.colorspace_settings.name = space


TUBE_LOOK = 'pipes_blue_tube'


def is_straight(model):
    return model.startswith(('blue_straight', 'blue_big_straight'))


def thickness(model):
    return 1.25 if 'big' in model else 1


def dress_tube(o, axis, middle, length, thick, up=Z, turn=0):
    """Take the pipe between the two flanges off this piece and lay the picture of dirt.tubes() around it, so that dust
    lies on top and dirt runs down. Returns the pipe. thick: how many times as thick as the download. turn: other marks."""
    lying = abs(axis.dot(up)) < 0.5
    if turn % 2 if lying else axis.dot(up) > 0:  # the picture starts at the top of a standing pipe
        axis = -axis
    low = -up if lying else X
    low = (low - axis * low.dot(axis)).normalized()  # here the picture starts, going around
    side = low.cross(axis)  # this way around, or the bumps would point inwards
    strip = (0 if lying else 2) + (length < 1.2)
    shift = 0 if lying else math.radians(30) * (5 * turn % 12)
    pipe = o.copy()
    pipe.data = o.data.copy()
    bpy.context.collection.objects.link(pipe)

    def is_pipe(face):
        return abs(face.normal.dot(axis)) < 0.1 and all(
            0.0625 < ((v.co - middle) - axis * (v.co - middle).dot(axis)).length / thick < 0.0705 for v in face.verts) \
            and max(abs((v.co - middle).dot(axis)) for v in face.verts) < length / 2 - 0.015 * thick
    for piece, keep in ((o, False), (pipe, True)):
        mesh = bmesh.new()
        mesh.from_mesh(piece.data)
        mesh.normal_update()
        bmesh.ops.delete(mesh, geom=[f for f in mesh.faces if is_pipe(f) != keep], context='FACES')
        if keep:
            layer = mesh.loops.layers.uv.active
            assert mesh.faces, f'{o.name}: no pipe found'
            for face in mesh.faces:
                around = [math.atan2(p.dot(side), p.dot(low)) for p in (l.vert.co - middle for l in face.loops)]
                around = [a + 2 * math.pi * round((around[0] - a) / (2 * math.pi)) + shift for a in around]
                whole = math.floor(sum(around) / len(around) / (2 * math.pi))
                for loop, a in zip(face.loops, around):
                    along = (loop.vert.co - middle).dot(axis) / (length - 0.05 * thick) + 0.5
                    loop[layer].uv = min(max(along, 0.001), 0.999), (strip + min(max(a / (2 * math.pi) - whole, 0.004), 0.996)) / len(dirt.STRIPS)
        mesh.to_mesh(piece.data)
        mesh.free()
    pipe.data.materials.clear()
    pipe.data.materials.append(bpy.data.materials[TUBE_LOOK])
    return pipe


def glow(strength):
    """Let the loaded model shine a little in its own colours: for light that Gazebo does not compute."""
    for material in bpy.data.materials:
        shader = next((n for n in material.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None) if material.node_tree else None
        if shader and shader.inputs['Base Color'].links:
            material.node_tree.links.new(shader.inputs['Base Color'].links[0].from_socket, shader.inputs['Emission Color'])
            shader.inputs['Emission Strength'].default_value = strength


def loose_parts(mesh):
    """The points of each piece that hangs together. Points in the same place count as one."""
    bmesh.ops.remove_doubles(mesh, verts=mesh.verts, dist=1e-5)
    left, parts = set(mesh.verts), []
    while left:
        part, todo = [], [left.pop()]
        while todo:
            v = todo.pop()
            part.append(v)
            near = {e.other_vert(v) for e in v.link_edges} & left
            left -= near
            todo += near
        parts.append(part)
    return parts


def assembly(name):
    source, colour, parts = ASSEMBLIES[name]
    load(source, sharp=False)  # seen from 2.5 m or more: 1K is enough
    if colour:
        paint_plain(name, colour)
    if name in GLOW:
        glow(GLOW[name])
    copies = []
    for piece, x, y, z, *turn in parts:
        o = bpy.data.objects[piece].copy()
        bpy.context.collection.objects.link(o)
        rx, ry, rz = (math.radians(a) for a in turn or (0, 0, 0))
        bake(o, Matrix.Translation((x, y, z)) @ Euler((rx, ry, rz)).to_matrix().to_4x4())
        copies.append(o)
    o = join(copies)
    if source == FACTORY:
        glass = [i for i, m in enumerate(o.data.materials) if m.name.endswith('_glass')]
        frame = next((i for i, m in enumerate(o.data.materials) if m.name.endswith('_windows')), 0)
        mesh = bmesh.new()
        mesh.from_mesh(o.data)
        if name == 'factory':  # nobody looks inside it: dark glass that is not see-through
            for face in mesh.faces:
                face.material_index = frame if face.material_index in glass else face.material_index
        else:
            bmesh.ops.delete(mesh, geom=[f for f in mesh.faces if f.material_index in glass], context='FACES')
            for part in loose_parts(mesh):  # the stone beams above and below stick out of our thinner wall
                if min(v.co.y for v in part) < 0.1 if name == 'window_steel' else max(v.co.z for v in part) > 2.21:
                    bmesh.ops.delete(mesh, geom=part, context='VERTS')
        mesh.to_mesh(o.data)
        if name != 'factory':  # zero in the middle of the lower edge, front at y = 0
            lo, hi = bounds(o)
            bake(o, Matrix.Translation((-(lo.x + hi.x) / 2, -lo.y, -lo.z)))
    if name == 'duct':  # wider and flatter, as in photo A
        bake(o, Matrix.Diagonal((1, 1.3, 0.75, 1)))
    if name in RESIZE:
        scale, place = RESIZE[name]
        bake(o, Matrix.Translation(place) @ Matrix.Diagonal((*scale, 1)))
    o.name = o.data.name = name
    export(MODELS / name / 'meshes' / f'{name}.glb', [o])
    write_model(name, mesh_visual(f'meshes/{name}.glb'), *bounds(o), 'box', f'Pieces of Poly Haven "{source}".')


def built(name):
    """Shapes made in panels.py and tanks.py: one for each look, and the look is written in the model file."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    shapes = []
    for look, objects in BUILT[name]().items():
        for o in objects:
            o.data.materials.clear()
            o.data.materials.append(bpy.data.materials.get(look) or bpy.data.materials.new(look))
        o = join(objects)
        o.name = o.data.name = f'{name}_{look}'
        shapes.append((look, o))
    export(MODELS / name / 'meshes' / f'{name}.glb', [o for _, o in shapes])
    lows, highs = zip(*(bounds(o) for _, o in shapes))
    visual = '\n'.join(mesh_visual(f'meshes/{name}.glb', submesh=o.name, name=o.name, extra=LOOKS[look]) for look, o in shapes)
    write_model(name, visual, Vector(map(min, zip(*lows))), Vector(map(max, zip(*highs))),
                'cylinder' if name in tanks.ROUND else 'box', f'Made by scripts/{"tanks" if name in tanks.BUILT else "panels"}.py.')


def split_valve(o, wheel):
    """Keep only the wheel of a valve, or everything but the wheel."""
    mesh = bmesh.new()
    mesh.from_mesh(o.data)
    welded = mesh.copy()  # loose_parts moves points together, so it gets a copy
    parts = [p for p in loose_parts(welded) if max(v.co.y for v in p) < -0.08]
    spots = {tuple(round(c, 4) for c in v.co) for p in parts for v in p}
    assert spots, 'no wheel found'
    bmesh.ops.delete(mesh, geom=[v for v in mesh.verts if (tuple(round(c, 4) for c in v.co) in spots) != wheel], context='VERTS')
    mesh.to_mesh(o.data)


def set_length(o, length):
    """Make a straight piece longer or shorter by moving its two ends. The tube between them stretches."""
    lo, hi = bounds(o)
    if hi.x > 2 * hi.z:  # a thin pipe: along x, zero at its start, without flanges
        o.data.transform(Matrix.Diagonal((length / hi.x, 1, 1, 1)))
        return
    old, new = (hi.z - lo.z) / 2, length / 2
    for v in o.data.vertices:  # zero is in the middle; 6 cm at each end is flange
        end = math.copysign(1, v.co.z)
        v.co.z = v.co.z + end * (new - old) if abs(v.co.z) > old - 0.06 else v.co.z * (new - 0.06) / (old - 0.06)


def joined(model, file):
    """Pieces of a mesh file put together: one shape for each material, because Gazebo shows only one per name."""
    groups = {}
    for piece, x, y, z, *turn in JOINED[model][1]:
        piece, _, length = piece.partition('@')
        o = bpy.data.objects[piece].copy()
        bpy.context.collection.objects.link(o)
        if length:
            o.data = o.data.copy()
            set_length(o, float(length))
        rx, ry, rz = (math.radians(a) for a in turn or (0, 0, 0))
        turn_only, (lo, hi) = Euler((rx, ry, rz)).to_matrix(), bounds(o)
        zero = ELBOW_CORNER * {'blue_elbow': 1, 'blue_big_elbow': 1.25}.get(piece, 0)
        bake(o, Matrix.Translation((x, y, z)) @ turn_only.to_4x4() @ Matrix.Translation(-zero))
        assert len(o.data.materials) == 1, piece
        groups.setdefault(o.data.materials[0].name, []).append(o)
        if is_straight(piece):
            pipes_so_far = groups.setdefault(TUBE_LOOK, [])
            pipes_so_far.append(dress_tube(o, turn_only @ Z, Vector((x, y, z)), hi.z - lo.z, thickness(piece), turn=len(pipes_so_far)))
    shapes = []
    for k, group in enumerate(groups.values(), 1):
        o = join(group)
        o.name = o.data.name = f'{model}_{k}'
        shapes.append(o)
    lows, highs = zip(*(bounds(o) for o in shapes))
    visual = '\n'.join(mesh_visual(f'model://ros2_car_description/meshes/{file}', submesh=o.name, name=o.name) for o in shapes)
    write_model(model, visual, Vector(map(min, zip(*lows))), Vector(map(max, zip(*highs))), 'box',
                f'Pieces of Poly Haven "{PIPES[file][0]}".')
    return shapes


def pipes(file, wanted):
    source, pieces = PIPES[file]
    load(source)
    if file == 'pipes_blue.glb':
        paint_blue()
        round_valve = fittings.check_valve()
        round_valve.name = CHECK_VALVE
        round_valve.data.materials.append(bpy.data.materials[TUBE_LOOK])
    chosen = []
    originals = {piece: bpy.data.objects[piece] for piece in pieces.values()}
    for piece, o in originals.items():  # keeps the names free for the copies
        o.name = o.data.name = f'original_{piece}'
    for model, piece in pieces.items():
        o = originals[piece].copy()  # one piece can be used in several sizes
        bpy.context.collection.objects.link(o)
        scale = SCALES.get(model, 1)
        if model.endswith(('_body', '_wheel')):
            o.data = o.data.copy()
            split_valve(o, model.endswith('_wheel'))
        # Without a scale this keeps the points around the piece's own zero.
        bake(o, Matrix.Diagonal((*(scale if isinstance(scale, tuple) else (scale,) * 3), 1)))
        if model in LENGTHS:
            set_length(o, LENGTHS[model])
        o.name = o.data.name = model
        chosen.append(o)
        if model in wanted and not model.startswith((*THIN, 'foot', 'cable_plug')):  # these are only used in joined shapes
            straight = 'cm' in model
            shapes = [model, f'{model}_tube'] if is_straight(model) else [model]
            visual = '\n'.join(mesh_visual(f'model://ros2_car_description/meshes/{file}', submesh=s, name='visual' if s == model else 'tube') for s in shapes)
            write_model(model, visual, *bounds(o), 'cylinder' if straight else 'box', f'Poly Haven "{source}", piece {piece}.')
    for model, (its_file, _) in JOINED.items():
        if its_file == file:
            chosen += joined(model, file)
    for o in [o for o in chosen if is_straight(o.name)]:  # last, because joined() needs the whole pieces
        lo, hi = bounds(o)
        tube = dress_tube(o, Z, Vector(), hi.z - lo.z, thickness(o.name), up=-X if o.name in LYING else Z)
        tube.name = tube.data.name = f'{o.name}_tube'
        chosen.append(tube)
    export(PACKAGE / 'meshes' / file, chosen)


everything = [*OBJECTS, *FUEL, *fittings.SETS, *BUILT, *ASSEMBLIES, *JOINED, *(m for _, pieces in PIPES.values() for m in pieces)]
names = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else everything
if unknown := set(names) - set(everything):
    sys.exit(f'Unknown: {sorted(unknown)}')
for name in names:
    if name in OBJECTS:
        poly_haven(name)
    elif name in FUEL:
        fuel(name)
    elif name in ASSEMBLIES:
        assembly(name)
    elif name in BUILT:
        built(name)
if set(fittings.SETS) & set(names):  # always all of them, because they share their pictures
    all_fittings()
for file, (_, pieces) in PIPES.items():
    if (set(pieces) | {m for m, (its_file, _) in JOINED.items() if its_file == file}) & set(names):
        pipes(file, names)
