"""Shapes of the west and south side: water tanks, their pipes, the platform, a bucket and cables. Used by prepare_models.py.

We found no free model of a plastic tank or a steel platform as in data/reference/A_modern/tanks_and_platform.jpg, so
they are built here from simple shapes, like the cabinet in panels.py. Each function returns {look: [objects]}.
Front looks to -y, zero is on the floor. Put on the west wall with yaw=90: then x runs north and y to the wall.
"""
import math

import bmesh
from mathutils import Matrix, Vector

import panels
from panels import box, label, lever, material, merge, new, round_part, switch_parts, tube

RADIUS, HIGH = 0.56, 2.15  # m, of a tank
# Outline of a tank from the floor up (radius, height): wall with a rib, shoulder, flat dome and a lid.
OUTLINE = [(0, 0), (0.545, 0), (0.56, 0.02), (0.56, 1.02), (0.553, 1.03), (0.553, 1.05), (0.56, 1.06), (0.56, 1.74), (0.548, 1.755),
           (0.548, 1.775), (0.56, 1.79), (0.555, 1.83), (0.52, 1.89), (0.42, 1.95), (0.24, 2.0), (0.21, 2.01), (0.21, 2.07),
           (0.235, 2.075), (0.235, 2.11), (0.21, 2.13), (0, HIGH)]


def revolve(outline, sides=48, high=1.0, around=2, start=0):
    """A round shape from its outline (radius, height). The picture goes `around` times around it, from `start` (0 to 1), and is `high` m tall."""
    mesh = bmesh.new()
    layer = mesh.loops.layers.uv.verify()
    rings = [[mesh.verts.new((r * math.cos(2 * math.pi * k / sides), r * math.sin(2 * math.pi * k / sides), z)) for k in range(sides if r else 1)]
             for r, z in outline]
    for (low, high_ring), (a, b) in zip(zip(rings, rings[1:]), zip(outline, outline[1:])):
        for k in range(sides):
            corners = [(low, k, a), (low, k + 1, a), (high_ring, k + 1, b), (high_ring, k, b)]
            corners = [c for i, c in enumerate(corners) if len(c[0]) > 1 or i in (0, 3)]  # a point in the middle counts once
            face = mesh.faces.new([ring[j % len(ring)] for ring, j, _ in corners])
            face.smooth = True
            for loop, (_, j, (_, z)) in zip(face.loops, corners):
                loop[layer].uv = (around * j / sides + start, z / high)
    mesh.normal_update()
    for edge in mesh.edges:
        edge.smooth = len(edge.link_faces) == 2 and edge.calc_face_angle(0) < 0.7
    return new('round', mesh)


def curved_label(radius, wide, z, high, steps=12):
    """A picture that lies around a tank, in the middle of its front."""
    mesh = bmesh.new()
    layer = mesh.loops.layers.uv.verify()
    row = []
    for k in range(steps + 1):
        a = -math.pi / 2 + (k / steps - 0.5) * wide / radius
        row.append([mesh.verts.new((radius * math.cos(a), radius * math.sin(a), z + s * high / 2)) for s in (-1, 1)])
    for k in range(steps):
        face = mesh.faces.new([row[k][0], row[k + 1][0], row[k + 1][1], row[k][1]])
        face.smooth = True
        for loop, uv in zip(face.loops, ((k, 0), (k + 1, 0), (k + 1, 1), (k, 1))):
            loop[layer].uv = (uv[0] / steps, uv[1])
    mesh.normal_update()
    return new('label', mesh)


def flange(centre, radius, axis):
    return round_part(centre, radius, 0.022, axis, 24)


def tank(start=0):
    """A plastic tank of 1.12 x 2.15 m. Its pipes are tank_fittings. start: where around it the picture begins."""
    ears = []
    for a in (30, 120, 210, 300):  # lifting ears on the shoulder, along its edge
        ear = box((-0.075, 0.47, 1.84), (0.075, 0.525, 2.02), 0.02, HIGH)
        ear.data.transform(Matrix.Rotation(math.radians(a), 4, 'Z'))
        ears.append(ear)
    return {'tank': [revolve(OUTLINE, high=HIGH, around=1, start=start), *ears], 'tank_label': [curved_label(RADIUS + 0.002, 0.46, 1.40, 0.115)]}


def tank_2():
    """The same tank with the other half of the picture in front, so the two tanks have different dirt."""
    return tank(0.5)


def tank_fittings():
    """Pipes, straps and floor clamps of one tank. The pipe on top joins the dark pipe on the west wall (0.5 m behind the middle)."""
    looks = {'dark': [tube([(0.12, 0.2, 1.97), (0.12, 0.2, 2.3), (0.12, 0.5, 2.3)], 0.035, 0.08), flange((0.12, 0.2, 2.03), 0.06, 'Z'),
                      tube([(-0.18, -0.2, 1.97), (-0.18, -0.2, 2.21), (-0.37, -0.49, 2.21), (-0.37, -0.49, 0.95)], 0.028, 0.07),
                      flange((-0.18, -0.2, 2.03), 0.05, 'Z'), round_part((-0.37, -0.49, 1.16), 0.042, 0.13, 'Z'), round_part((-0.37, -0.49, 0.96), 0.036, 0.05, 'Z')],
             'white': [round_part((0.30, -0.22, 2.02), 0.045, 0.14, 'Z', 20)],
             'red': [box((-0.38, -0.60, 1.145), (-0.36, -0.52, 1.175), 0.004), round_part((-0.37, -0.525, 1.16), 0.02, 0.03)],
             'steel': [box((-0.41, -0.50, 1.55), (-0.33, -0.43, 1.59), 0.003)]}
    looks['dark'] += [round_part((-0.18, -0.2, 2.15), 0.036, 0.04, 'Z'), round_part((-0.37, -0.49, 2.10), 0.036, 0.05, 'Z'), round_part((0.12, 0.2, 2.19), 0.045, 0.05, 'Z'),
                      round_part((0.30, -0.22, 2.10), 0.052, 0.03, 'Z', 20)]
    for a in (-155, -65, -25, 60, 120):  # degrees: straps from the shoulder to clamps on the floor
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        looks['steel'] += [tube([(0.50 * c, 0.50 * s, 1.90), (0.572 * c, 0.572 * s, 1.80), (0.60 * c, 0.60 * s, 0.09)], 0.003, 0.02),
                           box((0.60 * c - 0.05, 0.60 * s - 0.03, 0), (0.60 * c + 0.05, 0.60 * s + 0.03, 0.012), 0.002),
                           box((0.60 * c - 0.006, 0.60 * s - 0.03, 0), (0.60 * c + 0.006, 0.60 * s + 0.03, 0.09), 0.002)]
    return looks


def tank_outlet():
    """From the north tank to the inlet pipe of the pumps, and between the two tanks. Zero: under the middle of the north tank."""
    return {'dark': [tube([(0.42, -0.30, 0.22), (0.90, -0.30, 0.22), (0.90, -0.30, 0.52), (1.38, -0.30, 0.52)], 0.05, 0.1),
                     flange((0.50, -0.30, 0.22), 0.085, 'X'), flange((0.62, -0.30, 0.22), 0.085, 'X'), flange((1.32, -0.30, 0.52), 0.085, 'X'),
                     round_part((0.71, -0.30, 0.22), 0.065, 0.12, 'X'),
                     tube([(-0.85, -0.12, 0.22), (-0.40, -0.12, 0.22)], 0.05), flange((-0.55, -0.12, 0.22), 0.085, 'X'), flange((-0.70, -0.12, 0.22), 0.085, 'X')],
            'red': [round_part((0.71, -0.30, 0.30), 0.014, 0.06, 'Z'), box((0.70, -0.40, 0.32), (0.72, -0.26, 0.345), 0.004)]}


def tank_switches():
    """Two steel switch boxes on black posts with red caps, as in front of the tanks in the photo. Zero: between the posts."""
    parts, post = switch_parts(), 0.041 / 2
    looks = {'black': [], 'red': [], 'zinc': [], 'brushed': [], 'labels': []}
    for x in (-0.28, 0.28):
        looks['black'].append(box((x - post, -post, 0.012), (x + post, post, 1.62), 0.002))
        looks['red'].append(box((x - 0.024, -0.024, 1.61), (x + 0.024, 0.024, 1.64), 0.003))
        looks['zinc'].append(box((x - 0.06, -0.06, 0), (x + 0.06, 0.06, 0.012), 0.002))
    for z in (0.50, 0.98, 1.50):
        looks['black'].append(box((-0.36, -0.045, z), (0.36, -0.018, z + 0.041), 0.002))
        looks['red'] += [box((s * 0.36 - 0.012, -0.050, z - 0.004), (s * 0.36 + 0.012, -0.014, z + 0.045), 0.003) for s in (-1, 1)]
    for x in (-0.16, 0.16):
        looks['brushed'] += [box((x - 0.12, -0.105, 1.06), (x + 0.12, -0.045, 1.44), 0.004), box((x - 0.126, -0.118, 1.054), (x + 0.126, -0.10, 1.446), 0.005)]
        looks['labels'] += [label('on_off_strip', x - 0.075, -0.1195, 1.29, 0.24), label('orange_tag', x + 0.01, -0.1195, 1.095, 0.045), label('warning', x + 0.075, -0.1195, 1.165, 0.055)]
        merge(looks, lever(parts, x + 0.03, -0.118, 1.29, turn=-75, size=0.75))
        # A red clip at the end of the lever and a round brass tag below the box.
        looks['red'] += [box((x + 0.022, -0.166, 1.375), (x + 0.082, -0.140, 1.435), 0.006)]
        looks['brass'] = looks.get('brass', []) + [round_part((x - 0.05, -0.10, 1.02), 0.022, 0.003, 'Y', 20)]
        looks['dark'] = looks.get('dark', []) + [tube([(x, -0.075, 1.07), (x, -0.075, 0)], 0.016), tube([(x + 0.07, -0.075, 1.07), (x + 0.07, -0.075, 0)], 0.011)]
    return looks


def tank_piping():
    """Black pipes with orange valves and a gauge beside the switch boxes. They come from the dark pipe on the wall. Zero as tank_switches."""
    looks = {'dark': [], 'orange': [], 'white': [], 'black': [], 'steel': []}
    for x in (-0.41, 0.41):
        looks['dark'] += [tube([(x, 1.0, 2.3), (x, -0.08, 2.3), (x, -0.08, 0)], 0.028, 0.08), flange((x, -0.08, 0.011), 0.055, 'Z')]
        looks['steel'] += [box((x - 0.035, -0.112, z), (x + 0.035, -0.045, z + 0.02), 0.002) for z in (0.95, 1.92)]
        for z in (0.68, 1.18):
            looks['dark'] += [round_part((x, -0.08, z), 0.042, 0.13, 'Z')]
            looks['orange'] += [round_part((x, -0.08, z + d), 0.047, 0.028, 'Z') for d in (-0.05, 0.05)] + [round_part((x, -0.125, z), 0.022, 0.05), box((x - 0.008, -0.158, z - 0.04), (x + 0.008, -0.146, z + 0.04), 0.003)]
        for end, axis in (((x, 0.02, 2.3), 'Y'), ((x, -0.08, 2.2), 'Z'), ((x, -0.08, 0.36), 'Z')):
            looks['dark'].append(round_part(end, 0.036, 0.05, axis))
    # A steel pipe with flanges and two red wheels behind the boxes: up from the small pump, to the pipe on the wall.
    looks['pipe'] = [tube([(0.0, 0.17, 0.20), (0.0, 0.17, 1.86), (0.0, 1.0, 1.86), (0.0, 1.0, 2.25)], 0.030, 0.08)]
    looks['pipe'] += [round_part((0.0, 0.17, z), 0.055, 0.03, 'Z', 24) for z in (0.42, 0.75, 1.02, 1.55, 1.74)] + [round_part((0.0, 0.17, 0.88), 0.046, 0.16, 'Z', 24)]
    looks['pipe'].append(tube([(0.0, 0.17, 1.64), (0.27, 0.17, 1.64), (0.27, 0.17, 2.02)], 0.022, 0.06))
    looks['red'] = []
    for z, r in ((0.88, 0.075), (1.64, 0.065)):
        looks['steel'].append(round_part((0.0, 0.09, z), 0.010, 0.12))
        looks['red'] += [panels.ring((0.0, 0.035, z), r, r - 0.014, 0.014), box((-r + 0.006, 0.030, z - 0.006), (r - 0.006, 0.040, z + 0.006), 0), box((-0.006, 0.030, z - r + 0.006), (0.006, 0.040, z + r - 0.006), 0)]
    # Between the two pipes, over the boxes, with a branch to the gauge.
    looks['dark'] += [tube([(-0.41, -0.08, 1.80), (0.41, -0.08, 1.80)], 0.022), round_part((0.10, -0.08, 1.86), 0.012, 0.12, 'Z')]
    looks['steel'].append(round_part((0.10, -0.09, 1.96), 0.062, 0.05, 'Y', 24))
    looks['white'].append(round_part((0.10, -0.116, 1.96), 0.053, 0.004, 'Y', 24))
    looks['black'].append(panels.turned_box((0.10, 1.96), (-0.003, -0.121, -0.012), (0.003, -0.118, 0.042), 40))
    return looks


def tank_platform():
    """Steel platform of 1.8 x 1.0 m, 2.2 m high, with yellow rails and a ladder at its front."""
    w, d, z = 0.9, 0.5, 2.2
    looks = {'dark': [], 'grating': [box((-w, -d, z - 0.03), (w, d, z), 0.002)], 'yellow': [], 'zinc': []}
    for x in (-w + 0.04, w - 0.04):
        for y in (-d + 0.04, d - 0.04):
            looks['dark'].append(box((x - 0.04, y - 0.04, 0.012), (x + 0.04, y + 0.04, z - 0.03), 0.003))
            looks['zinc'].append(box((x - 0.07, y - 0.07 if y < 0 else y - 0.06, 0), (x + 0.07, y + 0.07 if y < 0 else y + 0.04, 0.012), 0.002))
        looks['dark'].append(box((x - 0.03, -d + 0.08, z - 0.15), (x + 0.03, d - 0.08, z - 0.03), 0.003))
    looks['dark'] += [box((-w, y - 0.03, z - 0.15), (w, y + 0.03, z - 0.03), 0.003) for y in (-d + 0.04, d - 0.04)]
    for x in (-w + 0.04, w - 0.04):  # slanted steel in the corners
        looks['dark'] += [slanted((x, side * (d - 0.06), z - 0.55), (x, side * (d - 0.42), z - 0.12)) for side in (-1, 1)]
    looks['dark'] += [slanted((side * (w - 0.06), y, z - 0.60), (side * (w - 0.50), y, z - 0.12)) for side in (-1, 1) for y in (-d + 0.04, d - 0.04)]
    looks['grating'] += [box((-w + 0.05 + 0.1 * k, -d + 0.07, z - 0.055), (-w + 0.056 + 0.1 * k, d - 0.07, z - 0.03), 0) for k in range(18)]
    gap = (0.40, 0.84)  # x of the two sides of the ladder: here the front rail is open
    front, posts = -d + 0.02, [(-w + 0.02, -d + 0.02), (-0.57, -d + 0.02), (-0.25, -d + 0.02), (0.08, -d + 0.02), (-w + 0.02, 0), (w - 0.02, 0), (gap[0], -d + 0.02), (w - 0.02, -d + 0.02), (-w + 0.02, d - 0.03), (w - 0.02, d - 0.03)]
    looks['yellow'] += [box((x - 0.02, y - 0.02, z), (x + 0.02, y + 0.02, z + 0.86), 0.003) for x, y in posts]
    for low, high in ((0.0, 0.10), (0.40, 0.44), (0.82, 0.86)):
        looks['yellow'] += [box((-w, front - 0.015, z + low), (gap[0], front + 0.015, z + high), 0.003)]
        looks['yellow'] += [box((x - 0.015, -d + 0.02, z + low), (x + 0.015, d - 0.03, z + high), 0.003) for x in (-w + 0.02, w - 0.02)]
    looks['yellow'] += [box((x - 0.012, -d - 0.035, 0), (x + 0.012, -d + 0.025, z + 0.86), 0.003) for x in gap]
    looks['yellow'] += [round_part((sum(gap) / 2, -d - 0.005, 0.28 * k), 0.013, gap[1] - gap[0], 'X', 10) for k in range(1, 8)]
    return looks


def slanted(start, end, thick=0.05):
    """A square steel bar between two points."""
    start, end = Vector(start), Vector(end)
    o = box((-thick / 2, -thick / 2, 0), (thick / 2, thick / 2, (end - start).length), 0.002)
    o.data.transform(Matrix.Translation(start) @ (end - start).to_track_quat('Z', 'Y').to_matrix().to_4x4())
    return o


def bucket():
    """A zinc bucket, 0.30 m tall, open at the top, with its handle hanging down."""
    wall = [(0, 0.012), (0.095, 0.012), (0.138, 0.29), (0.146, 0.295), (0.146, 0.30), (0.140, 0.30), (0.133, 0.29), (0.09, 0.02), (0, 0.02)]
    arc = [(0.146 * math.cos(a), -0.146 * math.sin(a), 0.275 - 0.075 * math.sin(a)) for a in (math.pi * k / 8 for k in range(9))]
    return {'zinc': [revolve(wall, 32, 0.5), revolve([(0.092, 0), (0.098, 0), (0.098, 0.014)], 32), tube(arc, 0.004, 0.01)]}


def smooth(points, steps=4):
    """More points between these, on a round curve through all of them (Catmull-Rom)."""
    p = [Vector(q) for q in (points[0], *points, points[-1])]
    line = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)
            for a, b, c, d in zip(p, p[1:], p[2:], p[3:]) for t in (k / steps for k in range(steps))]
    return line + [p[-1]]


def floor_cable():
    """A black cable from the electrical box on the south wall, in loops over the floor, with a plug at its end. World coordinates.
    It stays clear of the tool cart, which stands a little different in every run."""
    x, y, z = 4.80, -1.93, 0.010
    # No ring is like the next: each has its own size and middle, as when somebody drops a cable.
    loops = [(5.10 + (0.20 + 0.025 * math.sin(1.7 * t)) * math.cos(math.pi - t) + 0.008 * t, -1.20 + (0.15 + 0.022 * math.cos(2.3 * t + 1)) * math.sin(math.pi - t), z + 0.0015 * t)
             for t in (math.pi * k / 6 for k in range(31))]
    way = smooth([(x, y, 1.21), (x, y, 0.60), (x, y, 0.12), (x + 0.004, y + 0.03, 0.03), (x, y + 0.10, z), (x - 0.012, -1.68, z), (x + 0.020, -1.45, z), (x + 0.070, -1.30, z),
                  *loops, (5.415, -1.30, z + 0.012), (5.35, -1.39, z), (5.27, -1.43, z), (5.30, -1.455, z + 0.004), (5.39, -1.4594, 0.026)])
    # The plug lies on the floor: a red one for machines, with a grip, a collar and its pins.
    def plug(start, end, radius):
        return tube([(5.39 + start, -1.4594 - 0.058 * start, 0.026), (5.39 + end, -1.4594 - 0.058 * end, 0.026)], radius)
    pins = [plug(0.095, 0.118, 0.0028) for _ in range(4)]
    for k, pin in enumerate(pins):
        pin.data.transform(Matrix.Translation((0, 0.011 * math.cos(math.pi * (k + 0.5) / 2), 0.011 * math.sin(math.pi * (k + 0.5) / 2))))
    return {'black': [tube(way, 0.0075, 0.001), plug(-0.012, 0.012, 0.012), plug(0.008, 0.050, 0.0195)], 'red': [plug(0.050, 0.096, 0.0245), plug(0.094, 0.098, 0.0255)],
            'brass': pins}


def south_conduits():
    """Cable pipes from the power boxes on the south side to the ceiling, in front of the pipe on the wall. Zero: on the wall and
    floor in the middle of utility_box_green; yaw=180, so x runs west."""
    looks = {'zinc': [], 'steel': []}
    for x, low, radius in ((-0.15, 1.10, 0.017), (0.02, 1.10, 0.026), (0.19, 1.10, 0.017), (-0.85, 1.10, 0.017)):
        looks['zinc'] += [tube([(x, -0.2, low), (x, -0.2, panels.CEILING)], radius)] + [panels.clamp(x, -0.2, z, radius) for z in (1.14, 2.0, 3.2)]
    for x in (0.55, 0.65):  # from the box on the wall
        looks['zinc'] += [tube([(x, -0.06, 1.68), (x, -0.06, 2.05), (x, -0.2, 2.22), (x, -0.2, panels.CEILING)], 0.013), panels.clamp(x, -0.2, 3.2, 0.013)]
    for z in (1.98, 3.18):
        looks['steel'] += [box((-0.95, -0.18, z), (0.75, -0.15, z + 0.041), 0.002)] + [box((x - 0.02, -0.16, z), (x + 0.02, 0, z + 0.041), 0.002) for x in (-0.6, 0.36)]
    return looks


BUILT = {f.__name__: f for f in (tank, tank_2, tank_fittings, tank_outlet, tank_switches, tank_piping, tank_platform, bucket, floor_cable, south_conduits)}
ROUND = {'tank', 'tank_2', 'bucket'}  # these get a cylinder to bump into
LOOKS = {'tank': material('tank_plastic.jpg', rough=0.42, shine=0.4), 'tank_label': material('tank_label.png', rough=0.5),
         'pipe': material('brushed_steel.jpg', rough=0.4, metal=0.5, shine=0.6),
         'dark': material('dark_plastic.jpg', rough=0.55), 'red': material(colour='0.62 0.04 0.03', rough=0.45),
         'yellow': material('yellow_paint.jpg', rough=0.45), 'grating': material('grating.jpg', rough=0.7),
         'brass': material(colour='0.62 0.48 0.20', rough=0.35, metal=0.5),
         'orange': material(colour='0.80 0.20 0.04', rough=0.45)}
