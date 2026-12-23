#!/usr/bin/env python3
"""Makes the wall, floor and sign pictures and the flat shapes of the pump room, from data/candidates/textures.

Usage, on the laptop:
  docker run --rm -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/make_look.py
The colours and sizes at the top are the look of the whole room. Build again afterwards.
"""
import math
import pathlib

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'data/candidates/textures'
PACKAGE = ROOT / 'ws/src/ros2_car_description'

WALL = (195, 194, 187)      # paint colour, red green blue
WALL_PATCH = 4.8            # m, one wall picture covers this much, then it repeats
WALL_BLOCKS = (3, 4)        # the block picture (4 x 6 blocks) goes this often into one wall picture
FLOOR = 150                 # average brightness of the floor picture, 0 to 255
FLOOR_PATCH = 4.0           # m, one floor picture; there is a saw cut in the floor at its edge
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


def wall():
    across, down = WALL_BLOCKS
    small = (SIZE // across + 1, SIZE // down)

    def blocks(kind):
        tiled = np.tile(read('Tiles010', kind, small), (down, across, 1))
        return cv2.resize(tiled, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

    colour = blocks('color')
    colour /= np.median(colour)
    colour = np.clip(1 + (colour - 1) * 0.35, 0, 1.1)  # paint covers most of the joints
    rows, columns = 6 * down, 4 * across  # every block its own shade; the rows are shifted by half a block
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    row = y * rows // SIZE
    column = ((x * columns / SIZE + 0.5 * (row % 2)) % columns).astype(int)
    shade = 1 + np.random.default_rng(108).normal(0, 0.012, (rows, columns))[row, column]
    dirt = read('white_plaster_02', 'color', (SIZE, SIZE), grey=True)
    dirt = blur(dirt, 4) / dirt.mean() - 1  # large soft stains, 4.8 m wide, so they do not repeat with the blocks
    marks = np.tile(read('painted_worn_brick', 'color', (SIZE // 2, SIZE // 2), grey=True), (2, 2))
    marks = np.clip(marks / blur(marks, 25) - 1, -0.5, 0.1)
    height = (SIZE - 1 - y) / SIZE * WALL_PATCH  # m above the floor
    foot = 1 - 0.13 * np.exp(-height / 0.12) * (1 + 2 * dirt)
    colour *= (shade * (1 + 0.45 * dirt + 0.16 * marks) * foot)[:, :, None]
    write('wall_block_color.jpg', colour * np.array(WALL[::-1]))
    plaster = np.tile(read('white_plaster_02', 'normal', (SIZE // 4, SIZE // 4)), (4, 4, 1))
    flat = np.full_like(plaster, 127.5)
    flat[:, :, 0] = 255
    joints = add_normals(flat, blocks('normal'), 0.35)  # paint fills the joints
    write('wall_block_normal.jpg', add_normals(joints, plaster, 0.35))
    write('wall_block_rough.jpg', 150 + 60 * dirt - 40 * marks)


def floor():
    def twice(kind, grey=False):
        part = read('concrete_floor_worn_001', kind, (SIZE // 2, SIZE // 2), grey)
        return np.tile(part, (2, 2) if grey else (2, 2, 1))

    colour = twice('color')
    colour = 0.3 * colour + 0.7 * colour.mean(axis=2, keepdims=True)  # less green
    colour = FLOOR * (1 + 0.8 * (colour / colour.mean() - 1))
    dirt = read('white_plaster_02', 'color', (SIZE, SIZE), grey=True)[::-1]
    dirt = blur(dirt, 6) / dirt.mean() - 1
    y, x = np.mgrid[0:SIZE, 0:SIZE] / SIZE * FLOOR_PATCH
    cut = np.minimum.reduce([x, FLOOR_PATCH - x, y, FLOOR_PATCH - y]) < 0.003
    colour *= (1 + 0.45 * dirt)[:, :, None] * np.where(cut, 0.45, 1)[:, :, None]
    write('floor_paint_color.jpg', colour)
    # The download shows squares of 8 pixels in the glare of a lamp: blur them and add fine grain.
    grain = np.random.default_rng(108).normal(0, 2.5, (SIZE, SIZE, 3))
    write('floor_paint_normal.jpg', blur(twice('normal'), 5) + grain)
    rough = blur(twice('rough', grey=True), 1.5)
    write('floor_paint_rough.jpg', 105 + 0.7 * (rough - rough.mean()) - 90 * dirt + 80 * cut)


def base():
    colour = read('white_plaster_02', 'color', (1024, 1024))
    grey = colour.mean(axis=2, keepdims=True) * 0.6 + colour * 0.4
    write('base_concrete_color.jpg', grey * BASE / grey.mean())


def sign():
    colour = read('Sign016', 'color', (512, 512))
    alpha = read('Sign016', 'opacity', (512, 512), grey=True)
    cv2.imwrite(str(PACKAGE / 'textures/sign_rotating_parts.png'), np.dstack([colour, alpha]).astype(np.uint8))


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


if __name__ == '__main__':
    wall(), floor(), base(), sign()
    for length in (10, 12):
        a = length / 2
        shape(f'wall_{length}x4.obj', [([(-a, 0, 0), (a, 0, 0), (a, 0, 4), (-a, 0, 4)],
                                        [(0, 0), (length / WALL_PATCH, 0), (length / WALL_PATCH, 4 / WALL_PATCH),
                                         (0, 4 / WALL_PATCH)])], f'Flat wall {length} x 4 m, front to -y.')
    shape('floor_paint_12x10.obj', [([(-6, -5, 0), (6, -5, 0), (6, 5, 0), (-6, 5, 0)],
                                     [(0, 0), (12 / FLOOR_PATCH, 0), (12 / FLOOR_PATCH, 10 / FLOOR_PATCH),
                                      (0, 10 / FLOOR_PATCH)])], 'Flat floor 12 x 10 m.')
    block('pump_base.obj', 1.8, 0.75, 0.25)
