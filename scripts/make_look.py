#!/usr/bin/env python3
"""Makes the pictures of walls, floor and sign and the shapes of walls and floor of the pump room.

Reads data/candidates/textures, for the walls and the floor also textures_2k, and the room size, windows and door in worlds/pump_room.yaml.
Also makes the shapes of the ceiling: corrugated steel sheet and I-beams.

Usage, on the laptop:
  docker run --rm -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/make_look.py [name ...]
Names are the functions listed at the end, for example `tank zinc`; without names it makes everything (about 15 minutes).
`wall_3` or `floor_7` makes only that piece. One piece needs about 3 GB of memory.
The colours and sizes at the top are the look of the whole room. Build again afterwards.
"""
import math
import pathlib
import re
import sys

import cv2
import numpy as np
import yaml

from dirt import DUST, EARTH, GRIME, RustPhoto, specks
from fine_look import Canvas, fine_floor, fine_wall
from panel_labels import CELLS, LABELS, NAMES

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'data/candidates/textures'
PACKAGE = ROOT / 'ws/src/ros2_car_description'

WALL = (178, 177, 171)      # paint colour, red green blue
BAND = (78, 112, 134)       # colour of the painted band
BAND_ROWS = (6, 7)          # it covers these rows of blocks, counted from the floor: 1.2 to 1.4 m
WALL_PATCH = 4.8            # m, one wall picture covers this much, then the next one comes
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
DRY_MARK = (196, 187, 172)  # dry scuff and dust that only some runs have: lighter than the floor
SIZE = 2048                 # pixels, both sides

# Dirt, painted into the pictures of the walls, the floor and the concrete bases. Dry and dull: nothing may look wet.
# Its colours are in dirt.py, because the machines use them too.
# How much of the paint they cover at most, 0 to 1:
FLOOR_DIRT = {'path': 0.30, 'dust': 0.5, 'edge': 0.5, 'patch': 0.9, 'stain': 0.5}
# How much of the paint the layers cover in the end: WALL_LAYERS and FLOOR_LAYERS in fine_look.py.
BASE_DIRT = {'foot': 0.75, 'run': 0.6}
TANK_DIRT = {'foot': 0.8, 'run': 0.55, 'haze': 0.20, 'line': 0.6, 'dust': 0.45, 'splash': 0.55, 'scratch': 0.35}
SMALL_DIRT = {'dust': 0.35, 'rust': 0.75, 'panel': 0.16}  # dark pipes and yellow rails, steel posts, electrical panels
# Where it lies, in world metres. Pipes on the walls that drip: wall, from, to (x or y), height of their underside.
DRIPS = [('north', -2.2, 1.3, 1.85), ('north', 1.8, 6.4, 2.03), ('south', 0.2, 6.8, 2.35), ('west', 1.4, 6.0, 2.35), ('east', -2.0, 4.6, 2.87)]
# Concrete bases on the floor: x from, to, y from, to. As in pump_room.sdf.
BASES = [(-0.4, 1.4, 6.825, 7.575), (2.1, 3.9, 6.825, 7.575), (4.6, 6.4, 6.825, 7.575), (1.565, 4.325, 2.69, 3.81),
         (1.16, 1.5, 2.905, 3.245), (-2.19, -0.95, 2.1, 6.4)]
# Posts and pipes that stand on the floor (x, y): brown dirt gathers around them.
POSTS = [(1.25, 6.76), (3.85, 6.76), (6.1, 6.76), (6.62, 7.45), (-1.5, 7.2), (-1.5, 7.45), (1.66, 7.2), (4.16, 7.2), (1.78, 7.45), (4.3, 7.45),
         (5.0, 2.55), (5.25, 3.45), (1.55, 7.9), (6.75, 7.9), (6.8, -1.9), (-0.8, -1.9), (9.7, 4.5), (-2.1, 1.3)]
# Where people walk, besides the patrol route: door to desk, to the panels, to the pumps, to the tools, to the tanks.
PATHS = [[(8.1, -2.0), (7.9, 1.2), (8.2, 5.6)], [(7.9, 1.2), (8.9, 1.4)], [(7.1, 5.7), (4.4, 6.2), (-0.4, 6.2)],
         [(7.9, -0.9), (4.0, -0.8), (1.4, -1.1)], [(0.0, 5.7), (-0.5, 3.4), (-0.4, 0.6)]]
# Old dried stains: x, y, radius. Each one is drawn once in the whole room.
STAINS = [(4.75, 1.75, 0.34), (2.3, 1.35, 0.2), (6.35, 3.9, 0.27), (0.35, 4.3, 0.3), (-0.35, 1.9, 0.24), (5.75, -0.65, 0.3),
          (2.7, -0.75, 0.22), (8.35, 3.3, 0.26), (7.55, 6.75, 0.3), (3.4, 5.0, 0.24), (1.7, 6.0, 0.2), (0.6, -1.0, 0.27)]

# How sharp the pictures are: 2 gives 427 pixels per metre of wall and 512 per metre of floor, 3 half as much again.
# All others: walls 2, floor 3, because the camera sees the floor from much nearer. More does not fit in 4 GB of graphics memory.
WALL_DETAIL = {0: 3, 1: 3, 2: 3}  # the north wall with the pumps
FLOOR_DETAIL = {}
WALL_SPARE = 8              # a wall picture reaches this many pixels of the dirt map (4.7 mm each) over both ends
# Soft shadows where fixed things touch wall or floor. Never for loose things or anything that can go missing (config/faults.yaml):
# their shadow would stay behind. x from, to, y or z from, to, softness in m, strength 0 to 1. Round things: x, y, radius,
# softness, strength.
WALL_SHADOWS = {
    'north': [(3.78, 3.82, 0.15, 3.05, 0.03, 0.5), (6.38, 6.42, 0.15, 3.05, 0.03, 0.5),  # rails
              (3.09, 3.43, 0.98, 1.50, 0.09, 0.6), (5.59, 5.93, 0.98, 1.50, 0.09, 0.6),  # switch boxes
              (3.25, 3.28, 1.50, 4.0, 0.03, 0.35), (5.75, 5.78, 1.50, 4.0, 0.03, 0.35),  # cable pipes, standing
              (-2.2, 9.8, 2.03, 2.04, 0.04, 0.4), (-2.2, 9.8, 2.11, 2.12, 0.04, 0.3),  # cable pipes, lying
              (6.74, 6.76, 0, 4.0, 0.09, 0.4), (-2.2, 4.17, 0.56, 0.58, 0.16, 0.25), (7.05, 7.85, 0, 1.65, 0.12, 0.6),
              (5.07, 5.09, 0.76, 3.6, 0.05, 0.35), (6.16, 6.18, 1.06, 2.03, 0.03, 0.35), (6.12, 6.22, 0.86, 1.07, 0.05, 0.5),  # water pipe, socket
              (0.53, 0.88, 1.0, 1.50, 0.12, 0.45), (0.75, 0.78, 1.50, 4.0, 0.03, 0.35),  # box and cable of pump 1
              (1.52, 1.58, 0, 1.80, 0.08, 0.4), (-2.2, 1.45, 1.87, 1.93, 0.08, 0.4),  # dark pipe
              (8.08, 9.42, 0, 1.95, 0.12, 0.6), (8.54, 8.56, 1.95, 4.0, 0.06, 0.3), (8.66, 8.68, 1.95, 4.0, 0.06, 0.3)],  # console
    'east': [(0.65, 2.15, 0, 2.20, 0.12, 0.6), (4.95, 6.95, 0, 0.78, 0.15, 0.4),  # electrical panels, desk
             (4.98, 5.88, 1.32, 2.12, 0.09, 0.6), (5.94, 6.58, 1.40, 2.06, 0.09, 0.6), (5.92, 6.27, 2.12, 2.44, 0.09, 0.5),  # steel boxes
             (5.37, 5.39, 2.12, 4.0, 0.06, 0.3), (5.47, 5.49, 0, 1.32, 0.05, 0.3), (6.19, 6.29, 0, 0.90, 0.05, 0.3),  # their cable pipes
             (-2.0, 4.63, 3.07, 3.13, 0.08, 0.4), (-2.0, 4.42, 2.90, 2.94, 0.08, 0.35), (4.57, 4.63, 0, 0.72, 0.08, 0.4), (4.57, 4.63, 1.38, 3.10, 0.08, 0.4),  # pipes, not behind wall_valve_east: it can go missing
             (4.38, 4.42, 0, 2.92, 0.08, 0.35), (0.375, 0.505, 0.52, 0.68, 0.05, 0.5), (0.395, 0.415, 0, 0.52, 0.03, 0.35)],  # box beside the panels
    'south': [(6.58, 6.62, 0.15, 3.05, 0.03, 0.5), (3.78, 3.82, 0.15, 3.05, 0.03, 0.5), (0.98, 1.02, 0.15, 3.05, 0.03, 0.5),  # rails
              (0.2, 6.8, 2.37, 2.43, 0.08, 0.4), (6.77, 6.83, 0, 0.82, 0.08, 0.4), (6.77, 6.83, 1.48, 2.40, 0.08, 0.4), (0.17, 0.23, 2.40, 4.0, 0.08, 0.4), (-0.82, -0.78, 0, 4.0, 0.08, 0.4),  # pipes, not behind wall_valve_south
              (4.53, 4.87, 1.20, 1.70, 0.09, 0.6), (4.84, 5.76, 0, 1.12, 0.12, 0.6), (5.89, 6.41, 0, 1.12, 0.12, 0.6),  # power boxes
              (2.38, 3.06, 0, 0.65, 0.12, 0.5), (1.04, 1.96, 0, 1.88, 0.14, 0.35), (7.3, 8.9, 0, 2.20, 0.05, 0.5)],  # tool chest, rack, door
    'west': [(2.18, 2.22, 0.15, 3.05, 0.03, 0.5), (4.98, 5.02, 0.15, 3.05, 0.03, 0.5),  # rails
             (1.4, 6.0, 2.37, 2.43, 0.08, 0.4), (1.2, 6.2, 2.58, 2.62, 0.08, 0.35), (1.37, 1.43, 0, 2.40, 0.08, 0.4), (1.18, 1.22, 0, 2.60, 0.08, 0.35),
             (3.64, 3.68, 0.95, 2.37, 0.05, 0.4), (5.97, 6.03, 2.40, 4.0, 0.08, 0.4), (6.18, 6.22, 2.60, 4.0, 0.08, 0.35), (2.1, 6.4, 0, 0.10, 0.10, 0.6),  # pipes, tank base
             (5.25, 6.25, 0.10, 2.15, 0.20, 0.45), (4.0, 5.0, 0.10, 2.15, 0.20, 0.45), (0.46, 0.98, 0, 0.88, 0.14, 0.4)]}  # tanks, blue barrel
FLOOR_SHADOWS = [*((*base, 0.10, 0.75) for base in BASES),
                 *((x - 0.06, x + 0.06, y - 0.06, y + 0.06, 0.05, 0.5) for x, y in [(1.25, 6.76), (3.85, 6.76), (6.1, 6.76), (4.75, 3.55)]),  # switch posts
                 *((x - 0.10, x + 0.10, 2.36, 2.74, 0.06, 0.55) for x in (2.49, 3.25, 4.30)),  # posts of the pipe island
                 *((x, y, 0.06, 0.07, 0.5) for x, y in [(-1.5, 7.2), (-1.5, 7.45), (1.66, 7.2), (1.78, 7.45), (4.3, 7.45), (6.75, 7.9), (1.55, 7.9),
                                                       (6.8, -1.9), (-0.8, -1.9), (9.7, 4.6), (9.7, 4.4), (-2.1, 1.4), (-2.1, 1.2)]),
                 *((x, y, 0.09, 0.08, 0.5) for x, y in [(5.0, 2.55), (5.25, 3.45)]), (6.62, 7.45, 0.17, 0.10, 0.6),
                 (4.085, 4.235, 7.125, 7.275, 0.06, 0.55), (4.445, 4.595, 7.125, 7.275, 0.06, 0.55),  # feet of the inlet pipe
                 (-0.966, -0.816, 7.125, 7.275, 0.06, 0.55), (-1.575, -1.425, 7.125, 7.275, 0.06, 0.45), (1.96, 2.09, 7.135, 7.265, 0.06, 0.55),
                 (1.305, 1.455, 2.545, 2.695, 0.06, 0.55), (5.125, 5.275, 2.545, 2.695, 0.06, 0.55),  # feet of the pipe island
                 (0.135, 0.225, 6.735, 6.825, 0.04, 0.5), (2.725, 2.815, 6.735, 6.825, 0.04, 0.5), (2.255, 2.345, 3.815, 3.905, 0.04, 0.5),  # drain pipes
                 (4.33, 4.57, 6.765, 7.005, 0.04, 0.45), (5.43, 5.67, 1.33, 1.57, 0.04, 0.45), (4.44, 4.68, 2.43, 2.67, 0.04, 0.45),  # floor drains
                 (7.05, 7.85, 7.54, 8.0, 0.10, 0.75), (8.08, 9.42, 7.33, 8.0, 0.12, 0.75),  # cabinet, console
                 (8.73, 9.67, 4.95, 6.95, 0.14, 0.6), (9.30, 9.8, 0.65, 2.15, 0.10, 0.75),  # desk, electrical panels
                 (4.84, 5.76, -2.0, -1.55, 0.10, 0.75), (5.89, 6.41, -2.0, -1.55, 0.10, 0.75), (2.38, 3.06, -1.98, -1.56, 0.10, 0.65),  # power boxes, tool chest
                 (1.04, 1.96, -1.98, -1.37, 0.14, 0.45), (-1.34, 1.12, 0.28, 0.08, 0.7), (-1.83, 0.72, 0.28, 0.08, 0.7),  # rack, two barrels that stay
                 (8.99, 9.05, 5.78, 6.12, 0.04, 0.45),  # socket strip below the desk
                 (7.3, 8.9, -2.0, -1.98, 0.07, 0.6),  # door
                 (-2.2, 9.8, 7.98, 8.0, 0.12, 0.6), (-2.2, 9.8, -2.0, -1.98, 0.12, 0.6), (-2.2, -2.18, -2.0, 8.0, 0.12, 0.6), (9.78, 9.8, -2.0, 8.0, 0.12, 0.6)]
# Single dried runs on the walls (x or y, z, width, length, strength) and places where paint came off (x or y, z, radius). Each run looks different.
WALL_RUNS = {'north': [(5.70, 0.98, 0.10, 0.50, 0.7), (4.62, 2.03, 0.13, 0.75, 0.6), (3.55, 2.03, 0.10, 0.55, 0.6), (6.22, 2.03, 0.12, 0.85, 0.7),
                       (2.35, 2.03, 0.12, 0.70, 0.7), (0.15, 1.86, 0.11, 0.60, 0.7), (-1.35, 1.86, 0.13, 0.80, 0.6), (9.62, 2.03, 0.11, 0.90, 0.7)],
             'east': [(4.05, 1.00, 0.12, 0.55, 0.7), (2.45, 1.00, 0.10, 0.70, 0.6), (0.45, 1.00, 0.12, 0.60, 0.7), (-0.95, 1.00, 0.13, 0.75, 0.6), (7.35, 2.60, 0.13, 1.10, 0.6)],
             'south': [(3.45, 2.36, 0.12, 0.95, 0.7), (4.25, 2.36, 0.11, 0.60, 0.6), (2.20, 2.36, 0.13, 1.00, 0.6), (7.12, 1.40, 0.10, 0.65, 0.6), (-1.50, 2.70, 0.13, 1.20, 0.6)],
             'west': [(-1.15, 1.00, 0.12, 0.60, 0.7), (0.20, 1.00, 0.11, 0.75, 0.6), (1.75, 2.36, 0.12, 0.90, 0.7), (6.75, 2.20, 0.13, 1.00, 0.6)]}
WALL_CHIPS = {'north': [(4.45, 1.02, 0.13), (6.12, 0.42, 0.10), (6.98, 0.75, 0.12), (3.55, 0.50, 0.10), (5.10, 1.62, 0.08), (4.05, 0.28, 0.10),
                        (2.25, 0.45, 0.07), (1.95, 1.32, 0.05), (1.15, 0.72, 0.17), (-0.75, 1.52, 0.06), (-1.90, 0.38, 0.15), (9.60, 0.30, 0.14)],
              'east': [(7.30, 0.28, 0.15), (4.78, 0.62, 0.06), (3.15, 0.24, 0.17), (2.55, 0.71, 0.05), (-0.15, 0.36, 0.09), (-1.65, 1.42, 0.06), (7.72, 1.05, 0.10)],
              'south': [(-1.80, 0.30, 0.17), (-0.45, 1.15, 0.05), (2.20, 1.55, 0.06), (3.25, 0.26, 0.14), (4.30, 0.90, 0.07), (6.55, 0.35, 0.11), (7.08, 1.62, 0.05), (9.12, 0.27, 0.16)],
              'west': [(-1.70, 0.25, 0.16), (-0.45, 0.70, 0.06), (0.85, 0.33, 0.13), (1.78, 1.50, 0.06), (6.80, 0.29, 0.15), (7.55, 0.95, 0.07)]}
# Cracks (which one of the photo, from, to), each only once, and repaired places (x, y, width, length, turn).
CRACKS = [(0, (6.42, 6.80), (7.75, 6.05)), (1, (4.58, 6.86), (3.95, 6.03)), (2, (8.6, 7.2), (9.75, 6.5)), (3, (1.72, -0.35), (0.62, 0.72)),
          (4, (2.75, 0.35), (4.35, -0.45)), (5, (9.72, 0.25), (8.45, -0.55)), (6, (-0.85, 4.45), (0.75, 5.25)), (7, (5.05, 4.10), (4.60, 5.70))]
assert len({c[0] for c in CRACKS}) == len(CRACKS), 'a crack comes back'
MORTARS = [(6.95, 6.40, 0.55, 0.34, 4), (0.55, 1.62, 0.22, 0.36, -7), (3.95, 1.45, 0.62, 0.18, -3), (8.30, 4.65, 0.30, 0.44, 6)]
# The ways of a cart, faint marks of its two wheels: along the pumps, and from the door to the desk. How far x, y is from the middle.
WHEELS = [lambda x, y: np.where(y > 6, y - (6.33 + 0.10 * np.sin(0.9 * x) + 0.05 * np.sin(2.3 * x + 1)), 9),
          lambda x, y: np.where(y < 4.5, x - (8.05 + 0.12 * np.sin(0.8 * y) + 0.04 * np.sin(2.1 * y + 2)), 9)]

ROOM = yaml.safe_load((PACKAGE / 'worlds/pump_room.yaml').read_text())
WEST, EAST, SOUTH, NORTH, HIGH = (ROOM['room'][k] for k in ('x_min', 'x_max', 'y_min', 'y_max', 'height'))
# The wall pictures run on around the room, seen from inside: metres from the north-west corner to a place on a wall.
RUN_ON = {'north': lambda x: x - WEST, 'east': lambda y: EAST - WEST + NORTH - y,
          'south': lambda x: 2 * (EAST - WEST) + NORTH - SOUTH - (x - WEST), 'west': lambda y: 2 * (EAST - WEST) + NORTH - SOUTH + y - SOUTH}
WALL_PARTS = math.ceil(2 * (EAST - WEST + NORTH - SOUTH) / WALL_PATCH)  # wall pictures around the room
FLOOR_PARTS = math.ceil((EAST - WEST) / FLOOR_PATCH), math.ceil((NORTH - SOUTH) / FLOOR_PATCH)  # floor pictures along x and y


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


def cloud(seed, sigma):
    """Seamless soft random blobs, average 0, spread 1."""
    small = SIZE // 8
    blobs = blur(np.random.default_rng(seed).normal(0, 1, (small, small)).astype(np.float32), sigma / 8)
    return cv2.resize((blobs - blobs.mean()) / blobs.std(), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)


def noise(shape, sigma, seed):
    """Soft random blobs of about sigma pixels, average 0, spread 1. Does not repeat."""
    step = max(1, int(sigma / 4))
    small = np.random.default_rng(seed).normal(0, 1, (shape[0] // step + 2, shape[1] // step + 2)).astype(np.float32)
    small = cv2.GaussianBlur(small, (0, 0), sigma / step)
    return cv2.resize((small - small.mean()) / small.std(), shape[::-1], interpolation=cv2.INTER_CUBIC)


def cover(picture, layers):
    """Paint the layers (how much: 0 to 1 per pixel, colour) over the picture, one after the other."""
    for much, colour in layers:
        much = np.clip(much, 0, 0.95)[:, :, None]
        picture = picture * (1 - much) + much * np.array(colour[::-1], np.float32)
    return picture


def add_run(much, column, row, long, wide, strong):
    """One run of dirty water that dried: starts at this pixel, goes down, gets thinner and fades."""
    y = np.arange(max(0, int(row)), min(much.shape[0], int(row + long)))
    x = np.arange(max(0, int(column - 5 * wide - 3)), min(much.shape[1], int(column + 5 * wide + 4)))
    if len(x) == 0 or len(y) == 0:
        return
    t = ((y - row) / long)[:, None]
    middle = column + 0.6 * wide * np.sin(3.1 * t + column)
    shape = np.exp(-0.5 * ((x[None] - middle) / (wide * (1 - 0.5 * t))) ** 2) * np.minimum(1, 12 * t + 0.3) * (1 - t) ** 1.3
    part = much[y[0]:y[-1] + 1, x[0]:x[-1] + 1]
    part += (1 - part) * strong * shape


def wall_dirt():
    """The dirt of all walls in one long map of SIZE / 2 pixels per piece: haze, runs and foot, 0 to 1."""
    n = SIZE // 2
    scale = n / WALL_PATCH  # pixels per m
    shape = n, n * WALL_PARTS
    height = (n - 1 - np.arange(n, dtype=np.float32))[:, None] / scale
    rng = np.random.default_rng(201)
    rough, soft, wide = noise(shape, 0.03 * scale, 1), noise(shape, 0.15 * scale, 2), noise(shape, 0.7 * scale, 3)
    reach = np.clip(1 + 0.4 * wide + 0.35 * soft, 0.25, 2.5)  # in some places the dirt climbs higher
    foot = np.exp(-np.maximum(height - SKIRTING[0], 0) / (0.10 * reach)) * (1 + 0.25 * rough)
    haze = (np.exp(-height / (0.55 * reach)) + 0.35 * np.clip(0.5 * wide + 0.5 * soft - 0.3, 0, 1)) * (1 + 0.2 * rough)

    runs = np.zeros(shape, np.float32)
    def group(s, z, reach, strong):
        """A few thin runs close together with a wide faint one behind them."""
        column, row = s * scale, n - 1 - z * scale
        add_run(runs, column, row, 0.8 * reach * scale, 0.03 * scale, 0.35 * strong)
        for _ in range(rng.integers(2, 6)):
            add_run(runs, column + rng.normal(0, 0.03) * scale, row, rng.uniform(0.3, 1) * reach * scale,
                    rng.uniform(0.003, 0.010) * scale, rng.uniform(0.4, 1) * strong)
    for w, start, end, z in DRIPS:
        s, stop = sorted((RUN_ON[w](start), RUN_ON[w](end)))
        s += rng.uniform(0.2, 0.7)
        while s < stop:
            group(s, z, rng.uniform(0.4, 1.5), rng.uniform(0.4, 1))
            s += rng.uniform(0.5, 1.6)
    for w in ROOM['windows']:  # rain and dust run down below the corners of a window
        a, b = RUN_ON[w['wall']](w['from']), RUN_ON[w['wall']](w['to'])
        for s in (a, b, *rng.uniform(min(a, b), max(a, b), 3)):
            group(s, w['bottom'], rng.uniform(0.4, 1.0), rng.uniform(0.5, 1))
    rails = re.findall(r'<xacro:rail name="(\w+)_\d" x="([-\d.]+)" y="([-\d.]+)"', (PACKAGE / 'worlds/pump_room.sdf').read_text())
    assert rails, 'no rails found in pump_room.sdf'
    for w, x, y in rails:
        middle = RUN_ON[w](float(x if w in ('north', 'south') else y))
        for side in (-1, 1, -1, 1):
            group(middle + side * rng.uniform(0.02, 0.04), rng.uniform(0.7, 3.0), rng.uniform(0.3, 0.9), rng.uniform(0.3, 0.8))
    runs *= np.clip(1 + 0.3 * rough, 0.3, 1.6)

    return haze, runs, foot


def wall_piece(k):
    """Where the picture of wall piece k begins and how large it is: metres from the north-west corner, metres wide and high.
    It reaches a little over its ends, so that the next piece does not shine through at the seam, and ends at the ceiling."""
    step = WALL_PATCH / (SIZE // 2)
    long = min(WALL_PATCH, 2 * (EAST - WEST + NORTH - SOUTH) - k * WALL_PATCH)
    return k * WALL_PATCH - WALL_SPARE * step, (math.ceil(long / step) + 2 * WALL_SPARE) * step, math.ceil(HIGH / step) * step


def wall(only=None):
    """The wall pictures: colour, bumps and shine. only: just these pieces."""
    layers, step = wall_dirt(), WALL_PATCH / (SIZE // 2)
    shadows, runs, chips, n = [], [], [], 0
    for name, on in RUN_ON.items():  # from the places on one wall to metres along all walls
        shadows += [(*sorted((float(on(a)), float(on(b)))), *rest) for a, b, *rest in WALL_SHADOWS[name]]
        runs += [(n + i, float(on(x)), *rest) for i, (x, *rest) in enumerate(WALL_RUNS[name])]
        n += len(WALL_RUNS[name])
        chips += [(float(on(x)), *rest) for x, *rest in WALL_CHIPS[name]]
    block = WALL_PATCH / (4 * WALL_BLOCKS[0]), WALL_PATCH / (6 * WALL_BLOCKS[1])
    for k in range(WALL_PARTS) if only is None else only:
        left, long, high = wall_piece(k)
        columns, rows = round(long / step), round(high / step)
        times = WALL_DETAIL.get(k, 2)
        size = columns * times, rows * times
        part = np.arange(columns) + round(left / step)
        dirt = [cv2.resize(m[-rows:, part % m.shape[1]].astype(np.float32), size) for m in layers]
        dirt = dict(zip(('haze', 'runs', 'foot'), dirt))
        dirt['foot_wide'] = dirt['foot'][-round(0.2 / step * times)][None]
        canvas = Canvas(left, high, times / step, size[::-1], 302)
        band = np.floor(canvas.y / block[1])
        band = (band >= BAND_ROWS[0]) & (band < BAND_ROWS[1])
        paint = np.where(band[:, :, None], BAND[::-1], WALL[::-1]).astype(np.float32)
        write_fine(f'wall_{k}', fine_wall(canvas, dirt, paint, SKIRTING[0], block, shadows, runs, chips), 2)


def write_fine(name, surface, smaller):
    for kind, picture in zip(('color', 'normal', 'rough'), surface.pictures(smaller)):
        write(f'{name}_{kind}.jpg', picture)
    print(name, 'x'.join(map(str, surface.rough.shape[::-1])), flush=True)


def slab_place(i, j):
    """x0, x1, y0, y1 of a floor slab."""
    x, y = WEST + i * FLOOR_PATCH, SOUTH + j * FLOOR_PATCH
    return x, min(x + FLOOR_PATCH, EAST), y, min(y + FLOOR_PATCH, NORTH)


def fine_floor_piece(k, layers):
    """Floor slab k. Its picture covers the slab and nothing more, north at the top."""
    i, j = k % FLOOR_PARTS[0], k // FLOOR_PARTS[0]
    x0, x1, y0, y1 = place = slab_place(i, j)
    scale = SIZE / FLOOR_PATCH * FLOOR_DETAIL.get(k, 3) / 2
    size = round((x1 - x0) * scale), round((y1 - y0) * scale)
    canvas = Canvas(x0, y1, scale, size[::-1], 330 + k)
    half = SIZE / FLOOR_PATCH / 2  # pixels per m of the maps
    row, column = round(layers[0].shape[0] - (y1 - SOUTH) * half), round((x0 - WEST) * half)
    names = 'path', 'dust', 'patch', 'stains', 'edge'
    dirt = {name: cv2.resize(m[row:row + round((y1 - y0) * half), column:column + round((x1 - x0) * half)], size) / FLOOR_DIRT[name.rstrip('s')]
            for name, m in zip(names, layers)}
    cracks = [c for c in CRACKS if any(x0 <= x <= x1 and y0 <= y <= y1 for x, y in c[1:])]
    mortars = [m for m in MORTARS if x0 <= m[0] <= x1 and y0 <= m[1] <= y1]
    return fine_floor(canvas, dirt, FLOOR, place, FLOOR_SHADOWS, cracks, mortars, WHEELS)


def floor_dirt():
    """The dirt of the whole floor in one map, north at the top, SIZE / 2 pixels per slab: path, dust, patch, stains, edge."""
    n = SIZE // 2
    scale = n / FLOOR_PATCH
    shape = n * FLOOR_PARTS[1], n * FLOOR_PARTS[0]
    y, x = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    x, y = WEST + (x + 0.5) / scale, SOUTH + (shape[0] - 0.5 - y) / scale
    rough, soft, wide = noise(shape, 0.02 * scale, 11), noise(shape, 0.12 * scale, 12), noise(shape, 0.5 * scale, 13)
    walls = np.minimum.reduce([x - WEST, EAST - x, y - SOUTH, NORTH - y])
    bases = np.minimum.reduce([np.hypot(np.maximum(np.maximum(a - x, x - b), 0), np.maximum(np.maximum(c - y, y - d), 0)) for a, b, c, d in BASES])
    near = np.maximum(np.minimum(walls, bases), 0)

    route = [(0.0, 0.0), *((p['x'], p['y']) for p in ROOM['loop_route'])]
    away = np.full(shape, 99, np.float32)
    bent_x, bent_y = x + 0.12 * wide, y + 0.12 * noise(shape, 0.5 * scale, 14)  # nobody walks exactly straight
    for line in (route, *PATHS):
        for (x0, y0), (x1, y1) in zip(line, line[1:]):
            t = np.clip(((bent_x - x0) * (x1 - x0) + (bent_y - y0) * (y1 - y0)) / ((x1 - x0) ** 2 + (y1 - y0) ** 2), 0, 1)
            away = np.minimum(away, np.hypot(bent_x - x0 - t * (x1 - x0), bent_y - y0 - t * (y1 - y0)))
    path = FLOOR_DIRT['path'] * np.exp(-0.5 * (away / 0.38) ** 2) * np.clip(0.8 + 0.35 * soft + 0.15 * rough, 0, 1.5)

    dust = FLOOR_DIRT['dust'] * np.exp(-near / (0.28 * np.clip(1 + 0.5 * wide, 0.4, 2))) * np.clip(0.8 + 0.3 * soft + 0.15 * rough, 0, 1.4)
    edge = FLOOR_DIRT['edge'] * np.exp(-near / 0.035) * np.clip(0.8 + 0.4 * soft, 0.1, 1.5)
    patch = FLOOR_DIRT['patch'] * np.exp(-near / 0.16) * np.clip(0.9 * soft + 0.6 * wide - 0.35, 0, 1.2) * (1 + 0.2 * rough)
    posts = np.zeros(shape, np.float32)
    for k, (cx, cy) in enumerate(POSTS):
        size = 0.15 + 0.03 * (k % 4)
        far = np.hypot(x - cx - 0.04 * (k % 3 - 1), y - cy + 0.05 * (k % 2)) * np.clip(1 + 0.3 * soft + 0.08 * rough, 0.5, 2) / size
        posts = np.maximum(posts, (0.6 + 0.13 * (k % 4)) * np.exp(-0.5 * far ** 2))
    patch = np.maximum(patch, FLOOR_DIRT['patch'] * posts * np.clip(1 + 0.15 * rough, 0.6, 1.4))

    stains = np.zeros(shape, np.float32)
    for k, (cx, cy, radius) in enumerate(STAINS):  # dried from the outside in: a thin darker edge, faint inside
        column, row, r = int((cx - WEST) * scale), int(shape[0] - (cy - SOUTH) * scale), int(1.8 * radius * scale)
        at = np.s_[max(0, row - r):row + r, max(0, column - r):column + r]
        dx, dy = x[at] - cx, y[at] - cy
        far = np.hypot(dx, dy * (1.15 + 0.05 * (k % 5))) / radius
        far = far * (1 + 0.22 * noise(far.shape, 0.35 * radius * scale, 300 + k)) + 0.015 * rough[at]
        inside = 1 / (1 + np.exp(np.clip((far - 1) / 0.02, -50, 50)))
        ring = inside * (0.30 + 0.22 * soft[at] + 0.05 * rough[at] + 0.45 * np.exp(-np.maximum(1 - far, 0) / 0.05) + 0.2 * np.exp(-((far - 0.72) / 0.05) ** 2))
        stains[at] = np.maximum(stains[at], ring * (0.6 + 0.1 * (k % 5)))
    return path, dust, patch, stains * FLOOR_DIRT['stain'], edge


def floor(only=None):
    """The floor pictures: colour, bumps and shine. only: just these slabs."""
    layers = floor_dirt()
    for k in range(FLOOR_PARTS[0] * FLOOR_PARTS[1]) if only is None else only:
        write_fine(f'floor_{k}', fine_floor_piece(k, layers), 3)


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
    grey *= BASE / grey.mean()
    # The lowest 25 cm of the picture are the sides of the blocks: dirt near the floor and faint runs from the top edge.
    n, scale = 1024, 1024 / 1.5
    height = (n - 1 - np.arange(n, dtype=np.float32))[:, None] / scale
    soft = cv2.resize(cloud(21, 160), (n, n))
    side = height < 0.3
    foot = BASE_DIRT['foot'] * np.exp(-height / (0.045 * np.clip(1 + 0.5 * soft, 0.3, 2.2))) * side
    runs, rng = np.zeros((n, n), np.float32), np.random.default_rng(22)
    for _ in range(34):
        add_run(runs, rng.uniform(20, n - 20), n - 1 - 0.25 * scale, rng.uniform(0.1, 0.32) * scale, rng.uniform(0.004, 0.03) * scale, rng.uniform(0.3, 1))
    write('base_concrete_color.jpg', cover(grey, [(runs * BASE_DIRT['run'], GRIME), (foot, EARTH)]))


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
    # The plate on a motor, 12 x 7.5 cm, without a maker's name. The numbers fit a real motor of this size. One for each pump.
    for n in (1, 2, 3):
        picture = np.zeros((512, 512, 4), np.uint8)
        picture[96:416, 2:510] = (120, 122, 122, 255)
        picture[102:410, 8:504] = (196, 200, 200, 255)
        for y in (160, 222, 284, 346):
            picture[y:y + 3, 22:490] = (70, 70, 70, 255)
        picture[163:346, 255:258] = (70, 70, 70, 255)
        cv2.putText(picture, f'MOTOR  3~  P-10{n}', (70, 146), cv2.FONT_HERSHEY_DUPLEX, 1.25, (40, 40, 40, 255), 2, cv2.LINE_AA)
        for k, (left, right) in enumerate((('15 kW', '400 V'), ('1470 rpm', '50 Hz'), ('28 A', 'IP 55'))):
            for x, word in ((34, left), (270, right)):
                cv2.putText(picture, word, (x, 206 + 62 * k), cv2.FONT_HERSHEY_DUPLEX, 1.2, (40, 40, 40, 255), 2, cv2.LINE_AA)
        cv2.putText(picture, '118 kg   2019', (120, 394), cv2.FONT_HERSHEY_DUPLEX, 1.0, (40, 40, 40, 255), 2, cv2.LINE_AA)
        for x, y in ((24, 118), (488, 118), (24, 394), (488, 394)):
            cv2.circle(picture, (x, y), 9, (60, 60, 60, 255), -1, cv2.LINE_AA)
        cv2.imwrite(str(PACKAGE / f'textures/motor_plate_{n}.png'), picture)
    # Black band with the flow direction on the dark pipes, as in data/reference/A_modern. Square and clear around the band.
    for name, tip in (('left', 60), ('right', 452)):
        picture = np.zeros((512, 512, 4), np.uint8)
        picture[212:300] = (30, 30, 30, 255)
        text = 150 if name == 'left' else 60
        cv2.putText(picture, 'FLOW', (text, 283), cv2.FONT_HERSHEY_DUPLEX, 2.2, (225, 235, 225, 255), 6, cv2.LINE_AA)
        cv2.arrowedLine(picture, (tip + (70 if name == 'left' else -70), 256), (tip, 256), (90, 200, 60, 255), 12, cv2.LINE_AA, tipLength=0.45)
        cv2.imwrite(str(PACKAGE / f'textures/label_flow_{name}.png'), picture)


def tank():
    """Cream plastic that lets a little light through: darker up to the water level. One picture goes once around the tank and
    is as high as the tank. tank_1 shows one half of it in front, tank_2 the other half, so they have different dirt."""
    high, long = 2048, 4096
    stains = read('white_plaster_02', 'color', (2048, 2048), grey=True)
    stains = np.tile(blur(stains, 16) / stains.mean() - 1, (1, 2))
    scale = high / 2.15  # pixels per m
    height = (high - 1 - np.arange(high, dtype=np.float32))[:, None] / scale
    water = 1 / (1 + np.exp((height - 1.25) / 0.02))
    shade = (1 + 0.16 * stains) * (1 - 0.03 * water) * (1 - 0.18 * np.exp(-height / 0.05))
    clean = shade[:, :, None] * np.array(TANK[::-1]) * (1 - water[:, :, None] * np.array([0.02, 0, 0.005]))
    rng = np.random.default_rng(202)
    rough, soft, wide = (noise((high, long), size * scale, seed) for size, seed in ((0.015, 21), (0.08, 22), (0.35, 23)))
    grain = read('concrete_floor_worn_001', 'color', (512, 512), grey=True)
    grain = np.tile(np.clip(1 - 4 * (grain / blur(grain, 12) - 1), 0.4, 1.6), (4, 8))  # fine marks of a real surface
    foot = grain * TANK_DIRT['foot'] * np.exp(-height / (0.07 * np.clip(1 + 0.5 * wide + 0.3 * soft, 0.3, 2.5))) * (1 + 0.2 * rough)
    haze = grain * TANK_DIRT['haze'] * np.clip(np.exp(-height / 0.5) + 0.3 * wide + 0.2 * soft, 0, 1.2)
    line = TANK_DIRT['line'] * np.exp(-0.5 * ((height - 1.25) / 0.009) ** 2) * np.clip(0.6 + 0.6 * soft, 0, 1)  # dried edge at the water level
    runs = np.zeros((high, long), np.float32)
    for k in range(22):  # from the shoulder and the ribs, down
        column, start = (k + rng.uniform(0, 1)) / 22 * long, rng.choice((1.85, 1.75, 1.04))
        for _ in range(rng.integers(2, 6)):
            add_run(runs, column + rng.normal(0, 0.02) * scale, high - start * scale, rng.uniform(0.2, 0.9) * scale,
                    rng.uniform(0.003, 0.012) * scale, rng.uniform(0.4, 1))
    dust = TANK_DIRT['dust'] * np.clip((height - 1.80) / 0.1, 0, 1) * np.clip(0.8 + 0.3 * soft, 0, 1)
    # Splashes of floor water low down, and fine scratches where people and tools pass. Their shapes come from photos.
    drops, scratched = (cv2.imread(str(SOURCE.parent / f'textures_2k/{name}/opacity.jpg'), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
                        for name in ('SurfaceImperfections012', 'Scratches005'))
    drops, scratched = (np.tile(cv2.resize(p, (2048, 2048)), (1, 2)) for p in (drops, scratched))
    splash = TANK_DIRT['splash'] * drops * np.exp(-np.clip(height - 0.12, 0, None) / 0.22) * np.clip(0.9 + 0.4 * wide, 0.2, 1.4)
    scratches = TANK_DIRT['scratch'] * scratched * np.exp(-0.5 * ((height - 0.8) / 0.35) ** 2) * np.clip(0.4 + 0.5 * wide, 0, 1)
    write('tank_plastic.jpg', cover(clean, [(dust, DUST), (haze, EARTH), (scratches, GRIME), (splash, EARTH), (line, EARTH), (runs * TANK_DIRT['run'], EARTH), (foot, GRIME)]))
    picture = np.zeros((256, 1024, 4), np.uint8)
    picture[:] = (28, 28, 28, 0)
    cv2.putText(picture, 'W A T E R', (50, 180), cv2.FONT_HERSHEY_DUPLEX, 5.6, (28, 28, 28, 255), 34, cv2.LINE_AA)
    cv2.imwrite(str(PACKAGE / 'textures/tank_label.png'), picture)


def rust_photo():
    return RustPhoto(*(read(name, 'color', (SIZE, SIZE))[:, :, ::-1] / 255 for name in ('rusty_metal_02', 'rust_coarse_01')))


def real_rust(picture, much, size):
    """Rust from a photo on this share (0 to 1) of each place. size: m that the picture is wide and high."""
    high, wide = picture.shape[:2]
    up, across = np.mgrid[0:high, 0:wide].astype(np.float32)
    grow, rusty = rust_photo().at(across / wide * size[0], up / high * size[1])
    amount = SMALL_DIRT['rust'] * specks(much, grow)[:, :, None]
    return picture * (1 - amount) + amount * rusty[:, :, ::-1] * 255


def small_parts():
    """Dark plastic pipes and yellow paint, each with thin dust and scratches. 1 m of the part per picture."""
    n = 1024
    marks = read('painted_worn_brick', 'color', (n, n), grey=True)
    marks = np.clip(marks / blur(marks, 25) - 1, -0.3, 0.3)  # real scratches
    wide = cloud_small(n, 90, 33)
    dust = SMALL_DIRT['dust'] * np.clip(0.3 + 0.2 * wide - 2.5 * marks, 0, 1)
    def painted(colour, layers):
        return cover(np.ones((n, n, 1)) * np.array(colour[::-1], np.float32) * (1 + 0.25 * marks[:, :, None]), layers)
    write('dark_plastic.jpg', painted((78, 80, 83), [(dust, DUST)]))
    write('yellow_paint.jpg', real_rust(painted((231, 195, 40), [(0.5 * dust, GRIME)]), 0.05 + 0.04 * wide, (1, 1)))


def grating():
    """Green steel grid of the platform, 1 m per picture: flat bars every 32 mm, thin bars across every 100 mm, dark between them."""
    n = 1024
    row, column = np.mgrid[0:n, 0:n] / n
    bar, across = np.abs((column * 32) % 1 - 0.5), np.abs((row * 10) % 1 - 0.5)
    steel = np.maximum(np.clip((0.17 - bar) / 0.05, 0, 1), np.clip((0.05 - across) / 0.02, 0, 1))[:, :, None]
    spots = 1 + 0.10 * cloud_small(n, 40, 37)[:, :, None]
    picture = (1 - steel) * np.array((16, 20, 17)) + steel * np.array((66, 104, 72)) * spots  # blue green red
    write('grating.jpg', real_rust(picture, 0.04 + 0.05 * cloud_small(n, 60, 38), (1, 1)))


def cloud_small(n, sigma, seed):
    """Seamless soft random blobs for a picture of n pixels, average 0, spread 1."""
    blobs = blur(np.random.default_rng(seed).normal(0, 1, (n, n)).astype(np.float32), sigma)
    return (blobs - blobs.mean()) / blobs.std()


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
    p = place('checked')
    p[:] = (60, 160, 60)
    p[14:242, 14:242] = white
    text(p, 'CHECKED', (128, 52), 24, dark, 3)
    text(p, '03 / 2026', (128, 118), 24, (60, 60, 60), 3)
    text(p, 'NEXT 03 / 2027', (128, 172), 14, dark, 1)
    cv2.line(p, (40, 220), (110, 208), (150, 70, 30), 3, cv2.LINE_AA)  # signed by hand
    cv2.line(p, (110, 208), (90, 226), (150, 70, 30), 3, cv2.LINE_AA)
    cv2.line(p, (90, 226), (200, 206), (150, 70, 30), 3, cv2.LINE_AA)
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
    smudges = SMALL_DIRT['panel'] * np.clip(0.4 + 0.5 * cloud_small(1024, 90, 34) + 0.3 * cloud_small(1024, 20, 35), 0, 1)  # nearly clean
    # One metre of the cabinet per picture (panels.project), so the levers lie at 2 x 2 places in it: dark finger marks around them, and
    # paint rubbed off where hands touch the door. The middle and the end of a lever, in m from a corner of the cabinet's picture.
    row, column = np.mgrid[0:1024, 0:1024].astype(np.float32) / 1024
    up, spots = 1 - row, cloud_small(1024, 7, 36)
    prints, worn = np.zeros((1024, 1024), np.float32), np.zeros((1024, 1024), np.float32)
    rub = np.random.default_rng(306)
    for x0 in (0.0, 0.5):
        for z0 in (0.305, 0.805):
            for x, z, wide, high, much in ((0.21, -0.02, 0.040, 0.030, 1.0), (0.17, -0.075, 0.030, 0.045, 0.7), (-0.12, -0.165, 0.045, 0.022, 0.6)):
                x, z = x0 + x + rub.uniform(-0.012, 0.012), z0 + z + rub.uniform(-0.012, 0.012)
                across, along = (column - x + 0.5) % 1 - 0.5, (up - z + 0.5) % 1 - 0.5
                near = np.exp(-0.5 * ((across / wide) ** 2 + (along / high) ** 2))
                prints = np.maximum(prints, much * near)
                worn = np.maximum(worn, much * np.exp(-0.5 * ((across / (0.45 * wide)) ** 2 + (along / (0.45 * high)) ** 2)))
    prints = 0.62 * prints * np.clip(0.75 + 0.35 * spots, 0, 1.2)
    worn = 0.8 * np.clip((worn + 0.22 * spots + 4 * np.abs(stains) - 0.95) / 0.12, 0, 1) * np.clip(8 * worn - 1, 0, 1)
    write('panel_paint.jpg', cover((1 + 0.22 * stains + 0.012 * grain)[:, :, None] * np.array(PANEL[::-1]), [(smudges, GRIME), (prints, GRIME), (worn, (186, 187, 186))]))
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
    write('strut_clean_color.png', picture)  # for the upper half of a tall post: no foot, so no rust
    height = (2047 - np.arange(2048, dtype=np.float32))[:, None] / 2048 * 1.1  # m above the foot
    spots = noise((2048, 64), 12, 41)
    much = np.clip(0.9 * np.exp(-height / 0.08) * (1 + 0.3 * spots) + 0.03, 0, 1)
    write('strut_color.png', real_rust(cover(picture, [(0.3 * np.exp(-height / 0.25), GRIME)]), much, (0.041, 1.1)))


def zinc():
    """Zinc-coated steel: light grey with soft spots."""
    noise = np.random.default_rng(112).normal(0, 1, (512, 512))
    spots = [cv2.GaussianBlur(noise, (0, 0), s) * s for s in (3, 14)]
    grey = np.repeat((158 + 26 * spots[0] + 22 * spots[1])[:, :, None], 3, axis=2)
    much = cv2.resize(np.clip(0.02 + 0.05 * cloud_small(512, 30, 43), 0, 1), (1024, 1024))
    write('zinc_color.jpg', real_rust(cv2.resize(grey.astype(np.float32), (1024, 1024), interpolation=cv2.INTER_CUBIC), much, (1, 1)))


def dry_marks():
    """A dry scuff (streaks of something dragged) and spilled dust, for some runs: config/runs.yaml.

    Gazebo shows each point fully or not at all, so a soft edge is made of grains.
    """
    n = 1024
    y, x = (np.mgrid[:n, :n] / n - 0.5).astype(np.float32)
    grain, soft, wide = cloud_small(n, 1.6, 61), cloud_small(n, 12, 62), cloud_small(n, 60, 63)
    # Scuff: streaks along a flat bow, each with its own strength, broken along the way.
    along, across = x, y - 0.35 * x ** 2 + 0.03
    lines = cv2.GaussianBlur(np.random.default_rng(64).normal(0, 1, (4 * n, 1)).astype(np.float32), (1, 0), 0, sigmaY=7)[:, 0]
    streak = (lines / lines.std())[np.clip((across + 0.5) * n, 0, n - 1).astype(int)]
    scuff = 1.5 * streak + 0.5 * soft + 0.7 * grain - 45 * np.abs(across) ** 1.5 - 60 * np.abs(along) ** 4
    # Dust: thick in the middle, single grains outside.
    away = np.hypot(1.15 * x + 0.05 * wide, 1.5 * y + 0.04 * wide)
    dust = 1.3 * grain + 0.5 * soft + 2.0 - 11 * away
    inside = np.hypot(x, y) < 0.49
    for name, much in (('dry_scuff', scuff), ('dry_dust', dust)):
        shown = (much > 0) & inside
        colour = np.array(DRY_MARK[::-1], np.float32) * (1 + shown * (0.05 * soft + 0.04 * grain))[:, :, None]
        write(f'{name}.png', np.dstack([colour, 255 * shown]))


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


def block(name, x, y, z, cut=0.012, patch=1.5, shift=0):
    """A concrete block with its edges cut off, zero in the middle of its underside. shift: m, start of the picture."""
    def ring(inset, height):
        a, b = x / 2 - inset, y / 2 - inset
        c = cut
        return [(-a + c, -b, height), (a - c, -b, height), (a, -b + c, height), (a, b - c, height),
                (a - c, b, height), (-a + c, b, height), (-a, b - c, height), (-a, -b + c, height)]
    low, high, top = ring(0, 0), ring(0, z - cut), ring(cut, z)
    faces, along = [], shift
    for lower, upper in ((low, high), (high, top)):
        for i in range(8):
            j = (i + 1) % 8
            length = math.dist(lower[i], lower[j])
            v = lower[i][2] / patch, upper[i][2] / patch
            faces.append(([lower[i], lower[j], upper[j], upper[i]],
                          [(along / patch, v[0]), ((along + length) / patch, v[0]),
                           ((along + length) / patch, v[1]), (along / patch, v[1])]))
            along += length
    faces.append((top, [((p[0] + shift) / patch, p[1] / patch + 0.5) for p in top]))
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
    west, east, south, north, top = WEST, EAST, SOUTH, NORTH, HIGH
    wide, deep = east - west, north - south
    # Seen from inside, left to right: length, and the place s metres along the wall and d metres behind it.
    walls = {'north': (wide, lambda s, d, z: (west + s, north + d, z)),
             'east': (deep, lambda s, d, z: (east + d, north - s, z)),
             'south': (wide, lambda s, d, z: (east - s, south - d, z)),
             'west': (deep, lambda s, d, z: (west - d, south + s, z))}
    paint, shell, skirting, shade = [[] for _ in range(WALL_PARTS)], [], [], []
    start = 0  # the wall pictures run on around the corners, so every wall gets another part of them
    for wall, (length, at) in walls.items():
        holes = []
        for w in [*ROOM['windows'], {**ROOM['door'], 'bottom': 0}]:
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
            left, long, high = wall_piece(k)
            u0, u1 = ((start + s - left) / long for s in (s0, s1))
            paint[k].append(([at(s0, -0.005, z0), at(s1, -0.005, z0), at(s1, -0.005, z1), at(s0, -0.005, z1)],
                             [(u0, z0 / high), (u1, z0 / high), (u1, z1 / high), (u0, z1 / high)]))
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
    for k, faces in enumerate(paint):
        shape(f'room_wall_{k}.obj', faces, f'Inside of the walls, picture {k}.')
    shape('room_shell.obj', shell, 'The thickness of the walls: outside, window openings and what lies behind the paint.')
    shape('room_skirting.obj', skirting, 'Skirting along the walls.')

    shape('room_edges.obj', shade, 'Strips for the soft shade along the edges of the room.')

    ceiling_shapes(west, east, south, north, top)

    for k in range(FLOOR_PARTS[0] * FLOOR_PARTS[1]):  # the slabs between the saw cuts, each with a picture as large as itself
        x0, x1, y0, y1 = slab_place(k % FLOOR_PARTS[0], k // FLOOR_PARTS[0])
        shape(f'room_floor_{k}.obj', [([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], [(0, 0), (1, 0), (1, 1), (0, 1)])],
              f'Floor slab, picture {k}.')


def blocks():
    for k in range(3):  # each its own piece of the picture
        block(f'pump_base_{k + 1}.obj', 1.8, 0.75, 0.25, shift=0.55 * k)
    block('generator_base.obj', 2.76, 1.12, 0.15)
    block('tank_base.obj', 4.3, 1.24, 0.10)
    block('pipe_foot.obj', 0.34, 0.34, 0.1637)


if __name__ == '__main__':
    everything = {f.__name__: f for f in (wall, floor, base, yard, sky, deck, sign, tags, tank, small_parts, grating, strut, zinc, dry_marks, panel_labels,
                                          panel_paints, screen_plant, edge, room_shapes, blocks)}
    pieces = {f'{f.__name__}_{k}': (f, k) for f, n in ((wall, WALL_PARTS), (floor, FLOOR_PARTS[0] * FLOOR_PARTS[1])) for k in range(n)}
    names, some = sys.argv[1:] or [*everything], {}
    for name in names:
        if name in pieces:
            f, k = pieces[name]
            some.setdefault(f, []).append(k)
        else:
            everything[name]()
    for f, numbers in some.items():
        f(numbers)
