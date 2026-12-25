"""Walls and floor with sharp dirt that has its own shine and bumps. make_look.py uses this for the pieces in FINE_WALLS and FINE_FLOORS.

make_look.py says where dirt lies (soft maps, 0 to 1: the share of a place that is dirty). The photos in
data/candidates/textures_2k say how its edges look: see grown(). Every layer changes three things: colour, shine and height.
Pictures here are rows x columns, OpenCV colours (blue green red), row 0 at the top (north, or up). Places are in metres.
"""
import pathlib

import cv2
import numpy as np

from dirt import DUST, EARTH, GRIME, specks

SOURCE = pathlib.Path(__file__).resolve().parent.parent / 'data/candidates/textures_2k'
SMALLER = 2  # the shine and bump pictures have this many times fewer pixels per side than the colour picture

# Each layer: how much of the paint it covers at most, and how dull it is (roughness, 0 mirror to 1 dull).
WALL_LAYERS = {'haze': (0.13, 0.85), 'runs': (0.45, 0.80), 'foot': (0.50, 0.90), 'bare': (0.92, 0.74)}
FLOOR_LAYERS = {'path': (0.14, 0.42), 'dust': (0.38, 0.88), 'patch': (0.62, 0.84), 'stains': (0.24, 0.72), 'edge': (0.50, 0.88),
                'wheels': (0.32, 0.50), 'mortar': (0.95, 0.66)}
WALL_SHINE, FLOOR_SHINE = 0.55, 0.47  # roughness of clean paint and clean floor
PAINT_THICK, MORTAR_THICK = 0.0012, 0.0015  # m
CRACK_PARTS = (0, 760), (700, 1400), (1300, 2048)  # columns of the crack photo
TINT = np.array([0.98, 0.995, 1.0], np.float32)  # of clean concrete, blue green red
PLASTER = (158, 147, 129)   # below the paint
RUN = (98, 84, 69)          # dirty water that dried
WHEEL = (84, 81, 77)        # grey rubber, red green blue


def load(name, kind):
    picture = cv2.imread(str(SOURCE / name / f'{kind}.jpg'), 1 if kind in ('color', 'normal') else 0)
    assert picture is not None, f'{name}/{kind}.jpg is missing: run scripts/get_2k_textures.py'
    return picture


class Canvas:
    """One piece of wall or floor: its place in the room and the size of its picture."""

    def __init__(self, left, top, scale, shape, seed):
        """left, top: metres at the upper left corner. scale: pixels per metre."""
        self.scale, self.shape, self.rng = scale, shape, np.random.default_rng(seed)
        row, column = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
        self.x, self.y = left + (column + 0.5) / scale, top - (row + 0.5) / scale

    def lay(self, picture, wide, at=None):
        """A photo that is `wide` metres wide in reality, repeated over the piece from a random start (or from `at`, in pixels)."""
        columns = round(wide * self.scale)
        size = columns, round(columns * picture.shape[0] / picture.shape[1])
        small = cv2.resize(picture, size, interpolation=cv2.INTER_AREA if columns < picture.shape[1] else cv2.INTER_CUBIC)
        r, c = self.rng.integers(0, size[::-1]) if at is None else at
        return small[np.ix_((np.arange(self.shape[0]) + r) % size[1], (np.arange(self.shape[1]) + c) % size[0])]

    def grow(self, name, wide, kind='opacity', dark=False):
        """0 to 1, evenly spread: where in this photo dirt starts first. dark: it starts in the dark places."""
        photo = load(name, kind)
        photo = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY) if photo.ndim == 3 else photo
        share = np.cumsum(np.bincount(photo.ravel(), minlength=256)) / photo.size
        return self.lay((1 - share if dark else share)[photo].astype(np.float32), wide)

    def grain(self, name, wide, soft):
        """The fine light and dark of a photo, around 0, without its spots larger than `soft` metres."""
        grey = self.lay(cv2.cvtColor(load(name, 'color'), cv2.COLOR_BGR2GRAY).astype(np.float32), wide)
        return grey / cv2.GaussianBlur(grey, (0, 0), soft * self.scale) - 1

    def slopes(self, name, wide):
        """Bumps of a photo as two slopes: to the right and up."""
        normal = self.lay(load(name, 'normal').astype(np.float32), wide) / 127.5 - 1
        return normal[:, :, 2:0:-1] / np.maximum(normal[:, :, :1], 0.3)

    def slopes_of(self, height):
        """The same for a map of heights in metres."""
        height = cv2.GaussianBlur(height.astype(np.float32), (0, 0), 1)
        down, right = np.gradient(height, 1 / self.scale)
        return np.dstack([-right, down])

    def box_far(self, x0, x1, y0, y1=None):
        """Metres to a rectangle, 0 inside it. Without y1: to a circle, given as x, y, radius."""
        if y1 is None:
            return np.maximum(np.hypot(self.x - x0, self.y - x1) - y0, 0)
        return np.hypot(np.maximum(np.maximum(x0 - self.x, self.x - x1), 0), np.maximum(np.maximum(y0 - self.y, self.y - y1), 0))


class Surface:
    """Colour (0 to 255), roughness (0 to 1) and slopes of a piece, while the layers go on."""

    def __init__(self, colour, rough, slopes):
        self.colour, self.rough, self.slopes = colour, rough, slopes

    def put(self, much, colour, rough, flat=0.0):
        """A layer: how much it covers (0 to 1), its colour (red green blue, or a picture), its roughness. flat: fills the bumps."""
        much = np.clip(much, 0, 0.97)[:, :, None]
        colour = colour if np.ndim(colour) == 3 else np.array(colour[::-1], np.float32)
        self.colour = self.colour * (1 - much) + colour * much
        self.rough = self.rough * (1 - much[:, :, 0]) + rough * much[:, :, 0]
        self.slopes = self.slopes * (1 - flat * much)

    def fade(self, much, colour, rough, slopes):
        """Goes over into another surface where much is 1."""
        self.rough = self.rough * (1 - much) + rough * much
        much = much[:, :, None]
        self.colour, self.slopes = self.colour * (1 - much) + colour * much, self.slopes * (1 - much) + slopes * much

    def pictures(self):
        """Colour picture, bump picture, roughness picture; the last two are smaller."""
        size = self.rough.shape[1] // SMALLER, self.rough.shape[0] // SMALLER
        slopes = cv2.resize(self.slopes.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        normal = np.dstack([np.ones(slopes.shape[:2]), slopes[:, :, 1], slopes[:, :, 0]])
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        return self.colour, (normal + 1) * 127.5, cv2.resize(self.rough.astype(np.float32), size, interpolation=cv2.INTER_AREA) * 255


def touch(far, soft, strong):
    """Soft shadow around a thing that stands or hangs here: `far` metres away from it. A dark line and a wide faint part."""
    return strong * (0.35 * np.exp(-far / (0.2 * soft)) + 0.65 * np.exp(-far / soft))


def crack_of(which):
    """A crack of the photo from left to right: its points (n x 2, pixels, y down) and how deep it is at each (0 to 1).
    It is the darkest way through this part of the photo, found column by column."""
    left, right = CRACK_PARTS[which]
    grey = cv2.GaussianBlur(cv2.cvtColor(load('cracked_concrete_02', 'color'), cv2.COLOR_BGR2GRAY)[450:1250, left:right].astype(np.float32), (0, 0), 2)
    light = (grey / cv2.GaussianBlur(grey, (0, 0), 30)) ** 4
    cost, came = light[:, 0].copy(), np.zeros(light.shape, int)
    for c in range(1, light.shape[1]):
        steps = np.stack([np.pad(cost, 2, constant_values=1e9)[2 + s:2 + s + len(cost)] + 0.05 * abs(s) for s in range(-2, 3)])
        came[:, c] = np.arange(len(cost)) + steps.argmin(axis=0) - 2
        cost = steps.min(axis=0) + light[:, c]
    rows = [int(cost.argmin())]
    for c in range(light.shape[1] - 1, 0, -1):
        rows.append(came[rows[-1], c])
    rows = np.array(rows[::-1])
    dark = np.convolve(1 - light[rows, np.arange(len(rows))], np.ones(9) / 9, 'same')
    return np.column_stack([np.arange(len(rows)), rows])[::4].astype(float), np.clip(dark / np.percentile(dark, 80), 0, 1)[::4]


def lay_crack(canvas, which, start, end):
    """One crack of the photo, turned and sized so that it runs from start to end (x, y): 0 to 1 per pixel."""
    points, deep = crack_of(which)
    way = points[:, 0] + 1j * points[:, 1]
    a, b = (complex((x - canvas.x[0, 0]) * canvas.scale, (canvas.y[0, 0] - y) * canvas.scale) for x, y in (start, end))
    way = a + (way - way[0]) * (b - a) / (way[-1] - way[0])
    fine = 4  # draws it larger first, so that it can be thinner than one pixel
    at = np.column_stack([way.real, way.imag])
    x0, y0 = np.maximum(np.floor(at.min(axis=0)).astype(int) - 4, 0)
    x1, y1 = np.minimum(np.ceil(at.max(axis=0)).astype(int) + 4, canvas.shape[::-1])
    part = np.zeros(((y1 - y0) * fine, (x1 - x0) * fine), np.uint8)
    at = np.round((at - (x0, y0)) * fine).astype(int)
    thin = np.sin(np.linspace(0.25, 1, len(at)) * np.pi) ** 0.5  # it ends slowly
    for p, q, d, t in zip(at, at[1:], deep, thin):
        cv2.line(part, tuple(map(int, p)), tuple(map(int, q)), 255, max(1, round(fine * (0.4 + 1.2 * d) * t)))
    much = np.zeros(canvas.shape, np.float32)
    much[y0:y1, x0:x1] = cv2.resize(part, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA) / 255
    return much


def fine_wall(canvas, dirt, paint, clean, block, shadows, runs_at, chips_at):
    """A piece of painted block wall.
    dirt: soft maps 'haze', 'runs', 'foot' (0 to 1). paint: colour picture of the paint. clean: height of the skirting.
    block: width and height of a block. shadows: (x0, x1, z0, z1, soft, strong). runs_at: (x, z, wide, long, strong).
    chips_at: (x, z, size) where paint came off."""
    x, z = canvas.x, canvas.y
    # Joints: only the lines of the block photo, not the marble in its blocks.
    wide, high = block
    row = np.floor(z / high)
    along = (x - canvas.x[0, 0]) / wide + 0.5 * ((row + 1) % 2)
    joint = np.minimum(np.abs(z / high - np.round(z / high)) * high, np.abs(along - np.round(along)) * wide)
    near = np.exp(-(joint / 0.007) ** 2)
    def blocks(kind):  # 4 x 6 blocks in the photo, made as wide and high as ours
        photo = cv2.resize(load('Tiles010', kind), None, fx=1, fy=1.5 * high / wide, interpolation=cv2.INTER_AREA)
        return canvas.lay(photo.astype(np.float32), 4 * wide, (0, 0))
    tiles = blocks('color').mean(axis=2)
    lines = np.clip(1 - tiles / np.median(tiles), 0, 1) * near
    normal = blocks('normal') / 127.5 - 1
    joints = (normal[:, :, 2:0:-1] / np.maximum(normal[:, :, :1], 0.3)) * np.exp(-(joint / 0.012) ** 2)[:, :, None]

    fine, wide_spots = canvas.grain('painted_plaster_wall', 2.2, 0.05), canvas.grain('white_plaster_02', 3.1, 0.6)
    shade = canvas.rng.normal(0, 0.010, 4096)[(np.floor(along) * 37 + row * 101).astype(int) % 4096]  # every block its own
    colour = paint * ((1 + shade) * (1 + 0.8 * fine + 0.10 * wide_spots) * (1 - 0.55 * lines))[:, :, None]
    slopes = 0.55 * joints + 0.55 * canvas.slopes('painted_plaster_wall', 2.2) + 0.25 * canvas.slopes('white_plaster_02', 1.7)
    s = Surface(colour, WALL_SHINE + 0.05 * wide_spots, slopes)

    # Paint that came off, in the shapes of the photo. First, because dirt lies on it too.
    photo = canvas.lay(load('PaintedPlaster015', 'color').astype(np.float32), 1.5)
    off = np.clip((photo[:, :, 2] - photo[:, :, 0] - 14) / 10, 0, 1)
    grow = canvas.grow('SurfaceImperfections015', 1.1)
    spot = np.zeros(canvas.shape, np.float32)
    for cx, cz, size in chips_at:
        spot = np.maximum(spot, np.exp(-0.5 * (np.hypot(x - cx, 1.3 * (z - cz)) / size) ** 2))
    peeled = off * np.clip(4 * spot - 1, 0, 1)
    bare = np.maximum(peeled, specks(0.35 * spot * (joint < 0.006), grow, 0.05))
    concrete = np.array(PLASTER[::-1], np.float32) * (1 + 0.7 * canvas.grain('Concrete036', 1.6, 0.2))[:, :, None]
    s.put(WALL_LAYERS['bare'][0] * bare, concrete, WALL_LAYERS['bare'][1])
    s.slopes = s.slopes + 1.5 * canvas.slopes_of(-PAINT_THICK * peeled)
    s.colour *= 1 - 0.35 * np.clip(np.roll(1 - peeled, 2, axis=0) * peeled, 0, 1)[:, :, None]  # shade below the upper edge of the paint

    hold = np.clip(1 + 6 * lines - 3 * fine, 0.6, 1.8)  # dirt stays in joints and pores
    streaks = canvas.grow('SurfaceImperfections003', 1.3)
    much, dull = WALL_LAYERS['haze']
    s.put(much * specks(0.8 * dirt['haze'] * hold, 0.5 * canvas.grow('SurfaceImperfections008', 1.9) + 0.5 * streaks, 0.6), EARTH, dull)
    much, dull = WALL_LAYERS['runs']
    runs = specks(np.clip(1.1 * dirt['runs'], 0, 1), 0.65 * streaks + 0.35 * grow, 0.30)
    one = load('Leaking006', 'opacity').astype(np.float32) / 255
    for cx, cz, wide_run, long, strong in runs_at:
        size = max(2, round(wide_run * canvas.scale)), max(2, round(long * canvas.scale))
        part = cv2.resize(one[:, ::canvas.rng.choice((-1, 1))], size, interpolation=cv2.INTER_AREA) * strong
        r, c = int((canvas.y[0, 0] - cz) * canvas.scale), int((cx - wide_run / 2 - canvas.x[0, 0]) * canvas.scale)
        there = runs[max(r, 0):r + size[1], max(c, 0):c + size[0]]
        np.maximum(there, part[max(-r, 0):, max(-c, 0):][:there.shape[0], :there.shape[1]], out=there)
    s.put(much * runs, RUN, dull)
    much, dull = WALL_LAYERS['foot']
    climb = load('Leaking007', 'opacity').astype(np.float32) / 255
    climb = canvas.lay(np.vstack([np.zeros((7 * len(climb), climb.shape[1]), np.float32), climb]), 1.9,
                       (-(canvas.shape[0] - round((clean - 0.02) * canvas.scale)), canvas.rng.integers(0, 2048)))
    foot = np.clip(1.5 * climb * (z < 0.7) * np.clip(0.5 + dirt['foot_wide'], 0.3, 1.4) + specks(0.5 * dirt['foot'], grow, 0.4) * 0.5, 0, 1)
    s.put(much * foot, RUN, dull)
    dark = np.zeros(canvas.shape, np.float32)
    for x0, x1, z0, z1, soft, strong in shadows:
        dark = 1 - (1 - dark) * (1 - touch(canvas.box_far(x0, x1, z0, z1), soft, strong))
    s.colour *= (1 - dark)[:, :, None]
    return s


def fine_floor(canvas, dirt, bright, slab, shadows, cracks, mortar, wheels):
    """A concrete floor slab.
    dirt: soft maps 'path', 'dust', 'patch', 'stains', 'edge' (0 to 1). bright: average brightness. slab: x0, x1, y0, y1.
    shadows: (x0, x1, y0, y1, soft, strong), or round: (x, y, radius, soft, strong). cracks: (which, start, end). mortar: x, y, wide, long, turn in degrees or None.
    wheels: function that gives y of the middle between the two wheels at x, or None."""
    x, y = canvas.x, canvas.y
    photo = canvas.lay(load('concrete_floor_worn_001', 'color').astype(np.float32), 3.0)
    photo = 0.1 * photo + 0.9 * photo.mean(axis=2, keepdims=True)  # less yellow and green
    pores, spots = canvas.grain('Concrete036', 1.8, 0.03), canvas.grain('Concrete036', 3.6, 0.7)
    colour = bright * (1 + 0.55 * (photo / photo.mean() - 1)) * (1 + 0.32 * pores + 0.12 * spots)[:, :, None] * TINT
    own = canvas.lay(load('concrete_floor_worn_001', 'rough').astype(np.float32), 3.0) / 255
    slopes = 0.8 * canvas.slopes('concrete_floor_worn_001', 3.0) + 0.2 * canvas.slopes('Concrete036', 1.8)
    s = Surface(colour, FLOOR_SHINE + 0.5 * (own - own.mean()) + 0.05 * spots, slopes)

    dried = canvas.grow('SurfaceImperfections015', 1.2)
    dusty = canvas.grow('SurfaceImperfections008', 1.7)
    blobs = canvas.grow('dirty_concrete', 1.9, 'color', dark=True)
    hold = np.clip(1 - 3 * pores, 0.6, 1.6)  # dirt stays in the pores

    lines = np.zeros(canvas.shape, np.float32)
    for which, start, end in cracks:
        lines = np.maximum(lines, lay_crack(canvas, which, start, end))
    if mortar:
        cx, cy, wide, long, turn = mortar
        a = np.radians(turn)
        u, v = (x - cx) * np.cos(a) + (y - cy) * np.sin(a), (y - cy) * np.cos(a) - (x - cx) * np.sin(a)
        round_by = 0.03
        inside = round_by - np.hypot(np.maximum(np.abs(u) - wide / 2 + round_by, 0), np.maximum(np.abs(v) - long / 2 + round_by, 0))
        inside += 0.012 * (cv2.GaussianBlur(blobs, (0, 0), 9) - 0.5) + 0.006 * (dried - 0.5)
        fill = np.clip(inside / 0.003, 0, 1)
        lines = lines * (1 - fill)
        trowel = canvas.lay(load('Concrete036', 'color').astype(np.float32), 1.5)
        trowel = trowel.mean(axis=2, keepdims=True)
        strokes = canvas.grow('SurfaceImperfections003', 0.9)[:, :, None]
        s.put(FLOOR_LAYERS['mortar'][0] * fill, bright * 1.09 * (1 + 0.35 * (trowel / trowel.mean() - 1) + 0.10 * (strokes - 0.5)) * TINT,
              FLOOR_LAYERS['mortar'][1], flat=0.6)
        s.slopes = s.slopes + canvas.slopes_of(MORTAR_THICK * np.clip(inside / 0.012, 0, 1))
        s.colour *= (1 - 0.22 * np.exp(-(inside / 0.003) ** 2) * (dried > 0.45))[:, :, None]

    much, dull = FLOOR_LAYERS['path']
    s.put(much * specks(dirt['path'] * hold, dusty, 0.6), GRIME, dull)
    much, dull = FLOOR_LAYERS['dust']
    s.put(much * specks(0.9 * dirt['dust'], dusty, 0.45), DUST, dull, flat=0.4)
    if wheels:
        track = np.abs(np.abs(y - wheels(x)) - 0.23)
        rubber = np.clip((0.019 - track) / 0.004, 0, 1) * specks(0.75, 0.3 * dusty + 0.7 * dried, 0.5)
        s.put(FLOOR_LAYERS['wheels'][0] * rubber, WHEEL, FLOOR_LAYERS['wheels'][1])
    much, dull = FLOOR_LAYERS['stains']
    s.put(much * specks(1.1 * dirt['stains'], dried, 0.6), EARTH, dull)
    much, dull = FLOOR_LAYERS['patch']
    s.put(much * specks(1.05 * dirt['patch'], 0.5 * blobs + 0.5 * dried, 0.4), EARTH, dull, flat=0.3)
    much, dull = FLOOR_LAYERS['edge']
    s.put(much * specks(dirt['edge'], dried, 0.35), GRIME, dull)

    s.put(0.72 * lines, (52, 47, 41), 0.95)
    s.slopes = s.slopes + canvas.slopes_of(-0.002 * lines)
    x0, x1, y0, y1 = slab
    side = np.minimum.reduce([x - x0, x1 - x, y - y0, y1 - y])
    cut = np.clip((0.003 + 0.004 * (dried > 0.93) - side) / 0.001, 0, 1)  # the saw cut, with a few broken edges
    s.put(0.62 * cut, (45, 42, 38), 0.95)
    dark = np.zeros(canvas.shape, np.float32)
    for *place, soft, strong in shadows:
        dark = 1 - (1 - dark) * (1 - touch(canvas.box_far(*place), soft, strong))
    s.colour *= (1 - dark)[:, :, None]
    return s
