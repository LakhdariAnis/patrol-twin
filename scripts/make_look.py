#!/usr/bin/env python3
"""Makes the pictures of walls, floor and sign and the shapes of walls and floor of the pump room.

Reads data/candidates/textures and the room size, windows and door in worlds/pump_room.yaml.
Also makes the shapes of the ceiling: corrugated steel sheet and I-beams.

Usage, on the laptop:
  docker run --rm -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/make_look.py
The colours and sizes at the top are the look of the whole room. Build again afterwards.
"""
import math
import pathlib

import cv2
import numpy as np
import yaml

from panel_labels import CELLS, LABELS, NAMES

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
TANK = (232, 227, 205)      # cream plastic of the water tanks
SKIRTING = (0.12, 0.02)     # m, height and thickness
WALL_THICK = 0.2            # m
EDGE = (0.5, 0.4)           # m wide, and how dark (0 to 1): soft shade where walls, floor and ceiling meet
DECK = (0.2, 0.05)          # m, width and depth of one rib of the steel sheet above
BEAMS_ACROSS = (1.8, 5.8)   # x of the big beams, between the lamps
BEAMS_ALONG = (-1.0, 1.5, 4.5, 7.0)  # y of the small beams
SUN = -11                  # degrees, 0 = east, 90 = north: the sky photo is turned until its sun stands there
SKY = 0.5                   # brightness of the middle of the sky photo, 0 to 1
YARD = 128                  # average brightness of the asphalt outside
PANEL = (143, 146, 149)     # paint of the electrical panels, as in data/reference/A_modern/control_panel.jpg
DESK = 96                   # average brightness of the shiny desk
CABINET = (58, 70, 82)      # paint of the glossy cabinet
BASE = 172                  # average brightness of the concrete of the pump bases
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


def yard():
    colour = read('asphalt_02', 'color', (1024, 1024))
    write('yard_color.jpg', colour * YARD / colour.mean())
    write('yard_normal.jpg', read('asphalt_02', 'normal', (1024, 1024)))
    write('yard_rough.jpg', read('asphalt_02', 'rough', (1024, 1024)))


def sky():
    """The sky photo as a dome of 100 m around the hall. Gazebo's camera ignores the <sky> of a world file."""
    hdr = cv2.imread(str(SOURCE.parent / 'hdri/abandoned_tank_farm_03.hdr'), cv2.IMREAD_UNCHANGED)[:, :, :3]
    height, width = hdr.shape[:2]
    row, column = np.unravel_index(cv2.GaussianBlur(hdr.sum(axis=2), (0, 0), 10).argmax(), (height, width))
    print(f'The sun in the sky photo stands {90 - (row + 0.5) / height * 180:.0f} degrees high: use this in pump_room.sdf')
    hdr = hdr * SKY / np.median(hdr[:height // 2])
    low, high = -10, 80  # degrees above the horizon that the picture covers
    part = hdr[height * (90 - high) // 180:height * (90 - low) // 180]
    write('yard_sky.jpg', np.clip(part / (1 + 0.35 * part), 0, 1) ** (1 / 2.2) * 255)

    def corner(around, up):
        a, e = math.radians(around), math.radians(up)
        return ((100 * math.cos(a) * math.cos(e), 100 * math.sin(a) * math.cos(e), 100 * math.sin(e)),
                ((column + 0.5) / width - (around - SUN) / 360, (up - low) / (high - low)))

    faces = []
    for a in range(0, 360, 6):
        for e in range(low, high, 6):
            faces.append(tuple(zip(*(corner(*c) for c in ((a + 6, e), (a, e), (a, e + 6), (a + 6, e + 6))))))
    shape('yard_sky.obj', faces, 'Sky dome, seen from inside.')


def deck():
    """Light grey paint with the soft stains of plaster, one picture for 4 x 4 m."""
    stains = read('white_plaster_02', 'color', (1024, 1024), grey=True)
    write('deck_color.jpg', 172 * (1 + 0.35 * (stains / stains.mean() - 1))[:, :, None] * np.array([0.98, 1, 1]))


def base():
    colour = read('white_plaster_02', 'color', (1024, 1024))
    grey = colour.mean(axis=2, keepdims=True) * 0.6 + colour * 0.4
    write('base_concrete_color.jpg', grey * BASE / grey.mean())


def sign():
    colour = read('Sign016', 'color', (512, 512))
    alpha = read('Sign016', 'opacity', (512, 512), grey=True)
    cv2.imwrite(str(PACKAGE / 'textures/sign_rotating_parts.png'), np.dstack([colour, alpha]).astype(np.uint8))


def tags():
    """White plates with the machines' names. Square pictures, clear above and below the plate."""
    for name, text in {'pump_1': 'P-101', 'pump_2': 'P-102', 'pump_3': 'P-103', 'generator': 'G-201', 'tank_1': 'T-301', 'tank_2': 'T-302'}.items():
        picture = np.zeros((512, 512, 4), np.uint8)
        picture[156:356, 6:506] = (40, 40, 40, 255)
        picture[166:346, 16:496] = (222, 230, 232, 255)
        cv2.putText(picture, text, (40, 302), cv2.FONT_HERSHEY_DUPLEX, 4.0, (35, 35, 35, 255), 14, cv2.LINE_AA)
        cv2.imwrite(str(PACKAGE / f'textures/tag_{name}.png'), picture)
    # Black band with the flow direction on the dark pipes, as in data/reference/A_modern. Square and clear around the band.
    for name, tip in (('left', 60), ('right', 452)):
        picture = np.zeros((512, 512, 4), np.uint8)
        picture[212:300] = (30, 30, 30, 255)
        text = 150 if name == 'left' else 60
        cv2.putText(picture, 'FLOW', (text, 283), cv2.FONT_HERSHEY_DUPLEX, 2.2, (225, 235, 225, 255), 6, cv2.LINE_AA)
        cv2.arrowedLine(picture, (tip + (70 if name == 'left' else -70), 256), (tip, 256), (90, 200, 60, 255), 12, cv2.LINE_AA, tipLength=0.45)
        cv2.imwrite(str(PACKAGE / f'textures/label_flow_{name}.png'), picture)


def tank():
    """Cream plastic that lets a little light through: darker up to the water level. One picture is as high as the tank."""
    stains = read('white_plaster_02', 'color', (1024, 1024), grey=True)
    stains = blur(stains, 8) / stains.mean() - 1
    height = (1023 - np.mgrid[0:1024, 0:1024][0]) / 1024 * 2.15  # m
    water = 1 / (1 + np.exp((height - 1.25) / 0.02))
    shade = (1 + 0.16 * stains) * (1 - 0.03 * water) * (1 - 0.18 * np.exp(-height / 0.05))
    write('tank_plastic.jpg', shade[:, :, None] * np.array(TANK[::-1]) * (1 - water[:, :, None] * np.array([0.02, 0, 0.005])))
    picture = np.zeros((256, 1024, 4), np.uint8)
    picture[:] = (28, 28, 28, 0)
    cv2.putText(picture, 'W A T E R', (50, 180), cv2.FONT_HERSHEY_DUPLEX, 5.6, (28, 28, 28, 255), 34, cv2.LINE_AA)
    cv2.imwrite(str(PACKAGE / 'textures/tank_label.png'), picture)


def dirt():
    """Fine grains on the floor, densest in the middle. Gazebo shows a point fully or not at all, so there are only grains."""
    rng = np.random.default_rng(114)
    y, x = np.mgrid[-1:1:1024j, -1:1:1024j]
    clouds, grain = (cv2.GaussianBlur(rng.normal(0, 1, (1024, 1024)), (0, 0), s) * s * 3.5 for s in (50, 0.9))
    dense = np.clip(1 - np.hypot(x, y) ** 2, 0, 1) * np.clip(0.6 + 0.6 * clouds, 0, 1.2)
    shade = 92 + 14 * rng.normal(0, 1, (1024, 1024))
    picture = np.dstack([np.clip(shade * c, 0, 255) for c in (0.86, 0.94, 1)] + [255.0 * (grain > 3.2 - 1.9 * dense)])
    cv2.imwrite(str(PACKAGE / 'textures/floor_dirt.png'), picture.astype(np.uint8))


def text(picture, words, middle, high, colour, thick=2):
    """Words in capitals of this height in pixels, around this middle."""
    size = high / 21
    (wide, _), _ = cv2.getTextSize(words, cv2.FONT_HERSHEY_DUPLEX, size, thick)
    cv2.putText(picture, words, (round(middle[0] - wide / 2), round(middle[1] + high / 2)), cv2.FONT_HERSHEY_DUPLEX, size, colour, thick, cv2.LINE_AA)


def panel_labels():
    """All labels of the electrical panels in one picture. Their places are in panel_labels.py."""
    cell = SIZE // CELLS
    picture = np.full((SIZE, SIZE, 3), 40, np.uint8)
    white, dark, red, green, yellow = (228, 232, 232), (35, 35, 35), (40, 36, 196), (72, 128, 28), (20, 200, 245)

    def place(name):
        column, row, across, down = LABELS[name]
        return picture[row * cell:(row + down) * cell, column * cell:(column + across) * cell]

    for name in NAMES:
        p = place(name)
        p[:] = white
        text(p, name, (256, 64), min(46, 500 // len(name)), dark, 4)
        for x in (18, 494):
            cv2.circle(p, (x, 64), 7, (120, 120, 120), -1, cv2.LINE_AA)
    for name, colour, sign in (('on', red, 'I'), ('off', green, 'O')):
        p = place(name)
        p[:] = colour
        text(p, name.upper(), (64, 80), 38, white, 4)
        text(p, sign, (64, 180), 50, white, 5)
    p = place('mode')
    p[:] = (190, 186, 182)
    for words, middle in (('OFF', (128, 26)), ('HAND', (50, 66)), ('AUTO', (206, 66))):
        text(p, words, middle, 22, dark, 2)
    p = place('counter')
    p[:] = (30, 30, 30)
    cv2.rectangle(p, (28, 26), (200, 102), (150, 168, 160), -1)
    text(p, '8545.7', (114, 64), 32, (40, 44, 42), 3)
    cv2.circle(p, (228, 64), 9, (70, 70, 70), -1, cv2.LINE_AA)
    p = place('on_off')
    p[:] = white
    p[:, 372:396] = 30
    text(p, 'ON', (186, 64), 60, dark, 5)
    text(p, 'OFF', (582, 64), 60, dark, 5)
    p = place('on_off_strip')
    p[:256], p[256:] = 28, white
    for words, y, colour in (('ON', 90, white), ('I', 190, white), ('O', 320, dark), ('OFF', 430, dark)):
        text(p, words, (64, y), 44, colour, 5)
    p = place('orange_tag')
    p[:] = (30, 110, 240)
    text(p, 'T-301/302', (192, 64), 36, dark, 5)
    p = place('data')
    p[:] = (96, 80, 70)
    for k in range(6):
        cv2.line(p, (20, 40 + 36 * k), (236, 40 + 36 * k), (190, 180, 172), 2)
        text(p, ('TYPE', 'VOLT 400', 'AMP 32', 'HZ 50', 'NO 113', 'IP 54')[k], (90, 24 + 36 * k), 18, (225, 220, 215), 1)
    p = place('warning')
    p[:128], p[128:] = red, yellow
    text(p, 'DANGER', (128, 64), 44, white, 5)
    text(p, '400 V', (128, 192), 52, dark, 5)
    p = place('touch')
    p[:] = (206, 200, 196)
    cv2.rectangle(p, (44, 36), (340, 220), (72, 66, 58), -1)
    for k, colour in enumerate((green, (150, 140, 120), red, (150, 140, 120))):
        cv2.rectangle(p, (58 + 70 * k, 164), (116 + 70 * k, 204), colour, -1)
    text(p, 'PRESSURE 4.2 BAR', (192, 70), 20, (220, 230, 210), 2)
    text(p, 'FLOW 118 M3/H', (178, 120), 20, (220, 230, 210), 2)
    p = place('fan')
    p[:] = (226, 230, 230)
    for start, end, colour in ((180, 240, green), (240, 310, yellow), (310, 360, red)):
        cv2.ellipse(p, (256, 470), (235, 235), 0, start, end, colour, -1, cv2.LINE_AA)
    text(p, 'OFF', (110, 390), 36, white, 4)
    text(p, 'TRIP', (268, 300), 36, dark, 4)
    text(p, 'ON', (430, 420), 36, white, 4)
    cv2.circle(p, (60, 70), 22, (130, 130, 130), -1, cv2.LINE_AA)
    cv2.line(p, (44, 84), (76, 56), (50, 50, 50), 7)
    write('panel_labels.png', picture)


def panel_paints():
    """Grey paint with faint stains and fine grain, brushed steel, and the downloaded switch box in black."""
    stains = read('white_plaster_02', 'color', (1024, 1024), grey=True)
    stains = blur(stains, 2) / stains.mean() - 1
    grain = np.random.default_rng(113).normal(0, 1, (1024, 1024)).astype(np.float32)
    write('panel_paint.jpg', (1 + 0.22 * stains + 0.012 * grain)[:, :, None] * np.array(PANEL[::-1]))
    streaks = cv2.GaussianBlur(cv2.copyMakeBorder(grain, 0, 0, 200, 200, cv2.BORDER_WRAP), (0, 0), sigmaX=60, sigmaY=0.7)[:, 200:-200]
    clouds = blur(cv2.GaussianBlur(cv2.copyMakeBorder(grain, 60, 60, 400, 400, cv2.BORDER_WRAP), (0, 0), sigmaX=130, sigmaY=16)[60:-60, 400:-400], 2)
    write('brushed_steel.jpg', (176 + 2.5 * streaks / streaks.std() + 6 * clouds / clouds.std() + 30 * stains)[:, :, None] * np.array([1, 0.99, 0.98]))
    box = cv2.imread(str(SOURCE.parent / 'fuel/Electrical_Box/materials/textures/Electrical Box.png')).astype(np.float32)
    colourful = np.clip((box.max(axis=2) - box.min(axis=2) - 15) / 30, 0, 1)[:, :, None]
    write('switch_box.jpg', box * 0.42 * (1 - colourful) + np.clip(box * 1.9, 0, 255) * colourful)
    desk = cv2.imread(str(SOURCE.parent / 'polyhaven_2k/metal_office_desk/textures/metal_office_desk_diff_2k.jpg')).astype(np.float32)
    write('desk_paint.jpg', np.clip(desk * 0.5 + desk.mean(axis=(0, 1)) * 0.5, 0, None) * DESK / desk.mean())  # freshly painted: less dirt
    cabinet = cv2.imread(str(SOURCE.parent / 'fuel/MetalCabinet/meshes/MetalCabinet.png')).astype(np.float32)
    write('cabinet_paint.jpg', cabinet / np.median(cabinet) * np.array(CABINET[::-1]))


def screen_plant():
    """The one fixed picture on the desk screen: a plan of our plant, drawn here."""
    p = np.full((720, 1184, 3), (58, 44, 34), np.uint8)
    line, water, words = (150, 140, 128), (190, 140, 40), (235, 232, 225)
    cv2.rectangle(p, (0, 0), (1184, 64), (92, 66, 40), -1)
    text(p, 'PUMP ROOM - OVERVIEW', (300, 32), 28, words, 2)
    text(p, 'SIMULATION', (1050, 32), 24, (120, 220, 250), 2)
    cv2.line(p, (60, 170), (1124, 170), water, 14)
    cv2.line(p, (60, 440), (1124, 440), water, 14)
    for k, name in enumerate(('P-101', 'P-102', 'P-103')):
        x = 200 + 270 * k
        cv2.line(p, (x, 170), (x, 440), water, 10)
        cv2.circle(p, (x, 340), 46, (96, 190, 70) if k < 2 else line, -1, cv2.LINE_AA)
        cv2.circle(p, (x, 340), 46, words, 4, cv2.LINE_AA)
        cv2.fillPoly(p, [np.array([(x - 20, 362), (x + 20, 362), (x, 306)])], words, cv2.LINE_AA)
        cv2.fillPoly(p, [np.array([(x - 26, 216), (x + 26, 256), (x + 26, 216), (x - 26, 256)])], (60, 60, 215), cv2.LINE_AA)
        text(p, name, (x + 100, 340), 26, words, 2)
    cv2.rectangle(p, (960, 240), (1100, 400), line, 4)
    cv2.rectangle(p, (964, 300), (1096, 396), water, -1)
    text(p, 'G-201', (1030, 268), 26, words, 2)
    for k, (name, value) in enumerate((('PRESSURE', '4.2 BAR'), ('FLOW', '118 M3/H'), ('LEVEL', '64 %'), ('POWER', '32 KW'))):
        x = 40 + 284 * k
        cv2.rectangle(p, (x, 510), (x + 256, 680), (84, 66, 52), -1)
        text(p, name, (x + 128, 546), 24, line, 2)
        text(p, value, (x + 128, 612), 34, (130, 230, 170), 3)
    write('screen_plant.png', p)


def strut():
    """Light grey steel with 22 slots of 28 x 13 mm, for the posts of the switch boxes (4 cm x 1.1 m)."""
    grain = np.random.default_rng(111).normal(0, 1, (2048, 64))
    picture = np.repeat((166 + 5 * cv2.GaussianBlur(grain, (0, 0), 2) / 0.14)[:, :, None], 3, axis=2)
    for k in range(22):
        y = round((k + 0.5) * 2048 / 22)
        cv2.line(picture, (32, y - 16), (32, y + 16), (38, 38, 38), 20, cv2.LINE_AA)
    write('strut_color.png', picture)


def zinc():
    """Zinc-coated steel: light grey with soft spots."""
    noise = np.random.default_rng(112).normal(0, 1, (512, 512))
    spots = [cv2.GaussianBlur(noise, (0, 0), s) * s for s in (3, 14)]
    write('zinc_color.jpg', np.repeat((158 + 26 * spots[0] + 22 * spots[1])[:, :, None], 3, axis=2))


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


def beam(start, end, top, high, wide, thick=0.012):
    """The faces of a steel I-beam from start to end (x, y). Its upper side is at z = top."""
    along = np.subtract(end, start)
    side = np.array([along[1], -along[0]]) / np.linalg.norm(along)  # to the right
    w, t = wide / 2, thick / 2
    low, step = top - high, 2 * thick
    outline = [(-w, low), (w, low), (w, low + step), (t, low + step), (t, top - step), (w, top - step),
               (w, top), (-w, top), (-w, top - step), (-t, top - step), (-t, low + step), (-w, low + step)]
    points = [[(*(np.array(p) + side * s), z) for s, z in outline] for p in (start, end)]
    n = len(outline)
    return [([points[0][(i + 1) % n], points[0][i], points[1][i], points[1][(i + 1) % n]], [(0, 0)] * 4) for i in range(n)]


def ceiling_shapes(west, east, south, north, top):
    """Steel sheet with ribs along y, its lowest side 5 cm under the top of the walls, and the beams that carry it."""
    rib, deep = DECK
    low, sheet, beams = top - deep, [], []
    for k in range(round((east - west) / rib)):
        x = west + k * rib
        ribs = [(x, top), (x + 0.4 * rib, top), (x + 0.5 * rib, low), (x + 0.9 * rib, low), (x + rib, top)]
        for (x0, z0), (x1, z1) in zip(ribs, ribs[1:]):
            sheet.append(([(x1, south, z1), (x0, south, z0), (x0, north, z0), (x1, north, z1)],
                          [((x1 - west) / 4, 0), ((x0 - west) / 4, 0), ((x0 - west) / 4, 2.5), ((x1 - west) / 4, 2.5)]))
    for x in BEAMS_ACROSS:
        beams += beam((x, south), (x, north), low, 0.2, 0.15)
    for y in BEAMS_ALONG:
        beams += beam((west, y), (east, y), low, 0.14, 0.08)
    shape('room_deck.obj', sheet, 'Corrugated steel sheet above the room.')
    shape('room_beams.obj', beams, 'Steel beams under the sheet.')
    a = 60  # m, the ground outside, one asphalt picture for 4 x 4 m
    shape('yard.obj', [([(-a, -a, 0), (a, -a, 0), (a, a, 0), (-a, a, 0)], [(0, 0), (30, 0), (30, 30), (0, 30)])], 'Ground outside.')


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
        for w in [*facts['windows'], {**facts['door'], 'bottom': 0}]:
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
                    if h[2] > low:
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
        ends = [0, *(s for h in sorted(holes) if h[2] == 0 for s in h[:2]), length]  # it stops at the door
        for s0, s1 in zip(ends[::2], ends[1::2]):
            for (d0, z0), (d1, z1) in (((-thick, 0), (-thick, high - 0.01)), ((-thick, high - 0.01), (0, high))):
                skirting.append(([at(s0, d0, z0), at(s1, d0, z0), at(s1, d1, z1), at(s0, d1, z1)], none))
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

    ceiling_shapes(west, east, south, north, top)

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
    wall(), floor(), base(), yard(), sky(), deck(), sign(), tags(), tank(), dirt(), strut(), zinc(), panel_labels(), panel_paints(), screen_plant(), edge(), room_shapes()
    block('pump_base.obj', 1.8, 0.75, 0.25)
    block('generator_base.obj', 2.76, 1.12, 0.15)
    block('tank_base.obj', 4.3, 1.24, 0.10)
    block('pipe_foot.obj', 0.34, 0.34, 0.1637)
