#!/usr/bin/env python3
"""Makes the pictures of walls, floor and sign and the shapes of walls and floor of the pump room.

Reads data/candidates/textures and the room size and windows in worlds/pump_room.yaml.

Usage, on the laptop:
  docker run --rm -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/make_look.py
The colours and sizes at the top are the look of the whole room. Build again afterwards.
"""
import math
import pathlib

import cv2
import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'data/candidates/textures'
PACKAGE = ROOT / 'ws/src/ros2_car_description'

WALL = (178, 177, 171)      # paint colour, red green blue
BAND = (78, 112, 134)       # colour of the painted band
BAND_ROWS = (6, 7)          # it covers these rows of blocks, counted from the floor: 1.2 to 1.4 m
WALL_PATCH = 4.8            # m, one wall picture covers this much, then the other version comes
WALL_BLOCKS = (3, 4)        # the block picture (4 x 6 blocks) goes this often into one wall picture
FLOOR = 150                 # average brightness of the floor picture, 0 to 255
FLOOR_PATCH = 4.0           # m, one floor picture; there is a saw cut in the floor at its edge
SKIRTING = (0.12, 0.02)     # m, height and thickness
WALL_THICK = 0.2            # m
EDGE = (0.5, 0.4)           # m wide, and how dark (0 to 1): soft shade where walls, floor and ceiling meet
BASE = 150                  # average brightness of the concrete of the pump bases
SIZE = 2048                 # pixels, both sides


def read(name, kind, size, grey=False):
    picture = cv2.imread(str(SOURCE / name / f'{kind}.jpg'), 0 if grey else 1)
    assert picture is not None, f'{name}/{kind}.jpg is missing'
    return cv2.resize(picture, size, interpolation=cv2.INTER_AREA).astype(np.float32)


def write(name, picture):
    cv2.imwrite(str(PACKAGE / 'textures' / name), np.clip(picture, 0, 255).astype(np.uint8),
                [cv2.IMWRITE_JPEG_QUALITY, 95])


def blur(picture, sigma):
    """Blur that keeps the picture seamless."""
    pad = min(int(3 * sigma), picture.shape[0])
    wide = cv2.copyMakeBorder(picture, pad, pad, pad, pad, cv2.BORDER_WRAP)
    return cv2.GaussianBlur(wide, (0, 0), sigma)[pad:-pad, pad:-pad]


def add_normals(a, b, strength):
    """Bumps of picture b on top of picture a."""
    a, b = a / 127.5 - 1, b / 127.5 - 1
    a[:, :, 1:] += strength * b[:, :, 1:]  # OpenCV order: blue (up), green, red
    return (a / np.linalg.norm(a, axis=2, keepdims=True) + 1) * 127.5


def cloud(seed, sigma):
    """Seamless soft random blobs, average 0, spread 1."""
    small = SIZE // 8
    blobs = blur(np.random.default_rng(seed).normal(0, 1, (small, small)).astype(np.float32), sigma / 8)
    return cv2.resize((blobs - blobs.mean()) / blobs.std(), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)


def unrepeat(picture, seed, normals=False):
    """Hides that a picture was tiled: patches of a moved and turned copy of it, with soft edges."""
    rng = np.random.default_rng(seed)
    other = np.roll(picture[::-1, ::-1], tuple(rng.integers(SIZE // 8, SIZE // 2, 2)), (0, 1))
    if normals:  # a bump picture turned by 180 degrees: its sideways and upward slopes swap sign
        other = other.copy()
        other[:, :, 1:] = 255 - other[:, :, 1:]
    mask = np.clip(0.5 + 2 * cloud(seed, SIZE / 16), 0, 1)
    if picture.ndim == 3:
        mask = mask[:, :, None]
    return picture * (1 - mask) + other * mask


def wall():
    across, down = WALL_BLOCKS
    small = (SIZE // across + 1, SIZE // down)

    def blocks(kind):
        tiled = np.tile(read('Tiles010', kind, small), (down, across, 1))
        return cv2.resize(tiled, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

    joints = blocks('color')
    joints /= np.median(joints)
    joints = np.clip(1 + (joints - 1) * 0.35, 0, 1.1)  # paint covers most of the joints
    rows, columns = 6 * down, 4 * across  # every block its own shade; the rows are shifted by half a block
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    row = y * rows // SIZE
    column = ((x * columns / SIZE + 0.5 * (row % 2)) % columns).astype(int)
    stains = read('white_plaster_02', 'color', (SIZE, SIZE), grey=True)
    stains = blur(stains, 4) / stains.mean() - 1  # large soft stains, 4.8 m wide
    scratches = np.tile(read('painted_worn_brick', 'color', (SIZE // 2, SIZE // 2), grey=True), (2, 2))
    scratches = np.clip(scratches / blur(scratches, 25) - 1, -0.5, 0.1)
    height = (SIZE - 1 - y) / SIZE * WALL_PATCH  # m above the floor
    band = (rows - 1 - row >= BAND_ROWS[0]) & (rows - 1 - row < BAND_ROWS[1])
    paint = np.where(band[:, :, None], BAND[::-1], WALL[::-1])

    def version(seed):
        shade = np.random.default_rng(seed).normal(0, 0.006, (rows, columns))[row, column]
        turned = stains if seed % 2 == 0 else np.roll(stains[::-1, ::-1], SIZE // 3, 1)
        return shade, turned, unrepeat(scratches, seed)

    first = version(108)
    # The second version is the same at its left and right edge, so the two join without a seam.
    middle = np.clip(np.minimum(x, SIZE - 1 - x) / SIZE * WALL_PATCH / 0.8 - 0.25, 0, 1)
    second = [a * (1 - middle) + b * middle for a, b in zip(first, version(109))]
    for name, (shade, dirt, marks) in (('a', first), ('b', second)):
        foot = 1 - 0.13 * np.exp(-height / 0.12) * (1 + 2 * dirt)
        colour = joints * ((1 + shade) * (1 + 0.2 * dirt + 0.16 * marks) * foot)[:, :, None]
        write(f'wall_{name}_color.jpg', colour * paint)
        write(f'wall_{name}_rough.jpg', 150 + 60 * dirt - 40 * marks)
    plaster = np.tile(read('white_plaster_02', 'normal', (SIZE // 4, SIZE // 4)), (4, 4, 1))
    flat = np.full_like(plaster, 127.5)
    flat[:, :, 0] = 255
    bumps = add_normals(flat, blocks('normal'), 0.35)  # paint fills the joints
    write('wall_normal.jpg', add_normals(bumps, plaster, 0.35))


def floor():
    def twice(kind, seed, grey=False):
        part = read('concrete_floor_worn_001', kind, (SIZE // 2, SIZE // 2), grey)
        return unrepeat(np.tile(part, (2, 2) if grey else (2, 2, 1)), seed, kind == 'normal')

    y, x = np.mgrid[0:SIZE, 0:SIZE] / SIZE * FLOOR_PATCH
    cut = np.minimum.reduce([x, FLOOR_PATCH - x, y, FLOOR_PATCH - y]) < 0.003
    stains = read('white_plaster_02', 'color', (SIZE, SIZE), grey=True)[::-1]
    stains = blur(stains, 6) / stains.mean() - 1
    for name, seed, dirt in (('a', 208, stains), ('b', 209, np.roll(stains.T, SIZE // 3, 0))):
        colour = twice('color', seed)
        colour = 0.1 * colour + 0.9 * colour.mean(axis=2, keepdims=True)  # less yellow and green
        colour = FLOOR * (1 + 0.5 * (colour / colour.mean() - 1))
        colour *= (1 + 0.25 * dirt)[:, :, None] * np.where(cut, 0.45, 1)[:, :, None]
        write(f'floor_{name}_color.jpg', colour)
        # The download shows squares of 8 pixels in the glare of a lamp: blur them and add fine grain.
        grain = np.random.default_rng(seed).normal(0, 2.5, (SIZE, SIZE, 3))
        write(f'floor_{name}_normal.jpg', blur(twice('normal', seed), 5) + grain)
        rough = blur(twice('rough', seed, grey=True), 1.5)
        write(f'floor_{name}_rough.jpg', 105 + 0.7 * (rough - rough.mean()) - 60 * dirt + 80 * cut)


def base():
    colour = read('white_plaster_02', 'color', (1024, 1024))
    grey = colour.mean(axis=2, keepdims=True) * 0.6 + colour * 0.4
    write('base_concrete_color.jpg', grey * BASE / grey.mean())


def sign():
    colour = read('Sign016', 'color', (512, 512))
    alpha = read('Sign016', 'opacity', (512, 512), grey=True)
    cv2.imwrite(str(PACKAGE / 'textures/sign_rotating_parts.png'), np.dstack([colour, alpha]).astype(np.uint8))


def edge():
    """Soft shade next to an edge, which Gazebo does not draw itself: dark at the left, clear at the right."""
    fade = (1 - (np.arange(256) + 0.5) / 256) ** 2.5 * EDGE[1] * 255
    noise = np.random.default_rng(109).uniform(-0.5, 0.5, (64, 256))  # hides the steps between the greys
    picture = np.zeros((64, 256, 4))
    picture[:, :, 3] = np.clip(np.round(fade + noise), 0, 255)
    cv2.imwrite(str(PACKAGE / 'textures/edge_shade.png'), picture.astype(np.uint8))


def shape(name, faces, about):
    """Write faces (each: its corners, their picture places) as an .obj file."""
    lines, n = [f'# {about} Made by scripts/make_look.py.'], 1
    for i, (corners, uv) in enumerate(faces, 1):
        corners = np.array(corners, float)
        normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        normal /= np.linalg.norm(normal)
        lines += ['v {:.4f} {:.4f} {:.4f}'.format(*c) for c in corners]
        lines += ['vt {:.4f} {:.4f}'.format(*t) for t in uv]
        lines.append('vn {:.4f} {:.4f} {:.4f}'.format(*normal))
        for k in range(1, len(corners) - 1):
            lines.append('f ' + ' '.join(f'{j}/{j}/{i}' for j in (n, n + k, n + k + 1)))
        n += len(corners)
    (PACKAGE / 'meshes' / name).write_text('\n'.join(lines) + '\n')


def block(name, x, y, z, cut=0.012, patch=1.5):
    """A concrete block with its edges cut off, zero in the middle of its underside."""
    def ring(inset, height):
        a, b = x / 2 - inset, y / 2 - inset
        c = cut
        return [(-a + c, -b, height), (a - c, -b, height), (a, -b + c, height), (a, b - c, height),
                (a - c, b, height), (-a + c, b, height), (-a, b - c, height), (-a, -b + c, height)]
    low, high, top = ring(0, 0), ring(0, z - cut), ring(cut, z)
    faces, along = [], 0
    for lower, upper in ((low, high), (high, top)):
        for i in range(8):
            j = (i + 1) % 8
            length = math.dist(lower[i], lower[j])
            v = lower[i][2] / patch, upper[i][2] / patch
            faces.append(([lower[i], lower[j], upper[j], upper[i]],
                          [(along / patch, v[0]), ((along + length) / patch, v[0]),
                           ((along + length) / patch, v[1]), (along / patch, v[1])]))
            along += length
    faces.append((top, [(p[0] / patch, p[1] / patch) for p in top]))
    shape(name, faces, f'Concrete block {x} x {y} x {z} m.')


def room_shapes():
    """The walls with their window openings, the skirting and the floor, in world coordinates."""
    facts = yaml.safe_load((PACKAGE / 'worlds/pump_room.yaml').read_text())
    room = facts['room']
    west, east, south, north, top = (room[k] for k in ('x_min', 'x_max', 'y_min', 'y_max', 'height'))
    wide, deep = east - west, north - south
    # Seen from inside, left to right: length, and the place s metres along the wall and d metres behind it.
    walls = {'north': (wide, lambda s, d, z: (west + s, north + d, z)),
             'east': (deep, lambda s, d, z: (east + d, north - s, z)),
             'south': (wide, lambda s, d, z: (east - s, south - d, z)),
             'west': (deep, lambda s, d, z: (west - d, south + s, z))}
    paint, shell, skirting, shade = {'a': [], 'b': []}, [], [], []
    start = 0  # the wall pictures run on around the corners, so every wall gets another part of them
    for wall, (length, at) in walls.items():
        holes = []
        for w in facts['windows']:
            if w['wall'] == wall:
                ends = {'north': (w['from'] - west, w['to'] - west), 'south': (east - w['to'], east - w['from']),
                        'east': (north - w['to'], north - w['from']), 'west': (w['from'] - south, w['to'] - south)}
                holes.append((*ends[wall], w['bottom'], w['top']))

        def pieces(extra=()):
            """The wall without its holes, as rectangles s0, s1, z0, z1."""
            cuts = sorted({0, length, *extra, *(s for h in holes for s in h[:2])})
            for s0, s1 in zip(cuts, cuts[1:]):
                low = 0
                for h in sorted((h for h in holes if h[0] < (s0 + s1) / 2 < h[1]), key=lambda h: h[2]):
                    yield s0, s1, low, h[2]
                    low = h[3]
                yield s0, s1, low, top

        seams = [k * WALL_PATCH - start for k in range(20) if 0 < k * WALL_PATCH - start < length]
        painted = 0
        for s0, s1, z0, z1 in pieces(seams):
            k = int((start + (s0 + s1) / 2) // WALL_PATCH)
            u0, u1 = ((start + s) / WALL_PATCH - k for s in (s0, s1))
            paint['ab'[k % 2]].append(([at(s0, -0.005, z0), at(s1, -0.005, z0), at(s1, -0.005, z1), at(s0, -0.005, z1)],
                                       [(u0, z0 / WALL_PATCH), (u1, z0 / WALL_PATCH), (u1, z1 / WALL_PATCH), (u0, z1 / WALL_PATCH)]))
            painted += (s1 - s0) * (z1 - z0)
        opening = sum((h[1] - h[0]) * (h[3] - h[2]) for h in holes)
        assert abs(painted + opening - length * top) < 1e-6, f'{wall} wall: the pieces do not fill it'

        none = [(0, 0)] * 4
        t = WALL_THICK
        for s0, s1, z0, z1 in pieces():
            shell.append(([at(s0, 0, z0), at(s1, 0, z0), at(s1, 0, z1), at(s0, 0, z1)], none))
            a, b = s0 - t * (s0 == 0), s1 + t * (s1 == length)  # the outside reaches around the corners
            shell.append(([at(b, t, z0), at(a, t, z0), at(a, t, z1), at(b, t, z1)], none))
        for s0, s1, z0, z1 in holes:  # the four sides of the opening, through the thickness of the wall
            for (sa, za), (sb, zb) in (((s0, z0), (s1, z0)), ((s1, z0), (s1, z1)), ((s1, z1), (s0, z1)), ((s0, z1), (s0, z0))):
                shell.append(([at(sa, -0.005, za), at(sb, -0.005, zb), at(sb, t, zb), at(sa, t, za)], none))
        high, thick = SKIRTING
        for (d0, z0), (d1, z1) in (((-thick, 0), (-thick, high - 0.01)), ((-thick, high - 0.01), (0, high))):
            skirting.append(([at(0, d0, z0), at(length, d0, z0), at(length, d1, z1), at(0, d1, z1)], none))
        # Strips of shade: on the floor, up both corners and under the ceiling. The dark side is u = 0.
        e, near = EDGE[0], -0.009
        for corners, uv in (
                ([at(0, 0, 0.006), at(e, -e, 0.006), at(length - e, -e, 0.006), at(length, 0, 0.006)],
                 [(0, 0), (1, 0), (1, 1), (0, 1)]),
                ([at(0, near, 0), at(e, near, 0), at(e, near, top), at(0, near, top)], [(0, 0), (1, 0), (1, 1), (0, 1)]),
                ([at(length - e, near, 0), at(length, near, 0), at(length, near, top), at(length - e, near, top)],
                 [(1, 0), (0, 0), (0, 1), (1, 1)]),
                ([at(0, near, top - e), at(length, near, top - e), at(length, near, top), at(0, near, top)],
                 [(1, 0), (1, 1), (0, 1), (0, 0)])):
            shade.append((corners, uv))
        start += length
    shape('room_walls_a.obj', paint['a'], 'Inside of the walls, first picture.')
    shape('room_walls_b.obj', paint['b'], 'Inside of the walls, second picture.')
    shape('room_shell.obj', shell, 'The thickness of the walls: outside, window openings and what lies behind the paint.')
    shape('room_skirting.obj', skirting, 'Skirting along the walls.')

    shape('room_edges.obj', shade, 'Strips for the soft shade along the edges of the room.')

    # Floor slabs between the saw cuts: two pictures, each turned four ways, so no slab looks like another nearby.
    slabs, p = {'a': [], 'b': []}, FLOOR_PATCH
    for i in range(math.ceil(wide / p)):
        for j in range(math.ceil(deep / p)):
            a, b = min(p, wide - i * p), min(p, deep - j * p)
            uv = [(0, 0), (a / p, 0), (a / p, b / p), (0, b / p)]
            for _ in range((i + 2 * j) % 4):
                uv = [(1 - v, u) for u, v in uv]
            x, y = west + i * p, south + j * p
            slabs['ab'[(i + j) % 2]].append(([(x, y, 0), (x + a, y, 0), (x + a, y + b, 0), (x, y + b, 0)], uv))
    for name, faces in slabs.items():
        shape(f'room_floor_{name}.obj', faces, 'Floor slabs, picture ' + name + '.')


if __name__ == '__main__':
    wall(), floor(), base(), sign(), edge(), room_shapes()
    block('pump_base.obj', 1.8, 0.75, 0.25)
