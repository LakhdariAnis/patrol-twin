"""Colours of dirt and rust, and painting them on a model at the place in the room where they start.

make_look.py uses the colours. prepare_models.py uses the rest, inside Blender (numpy, no OpenCV).
A `Places` says for every pixel of a model's picture where on the model it lies. Everything is dry and dull.
"""
import numpy as np

# Red green blue, 0 to 255. The first four are also on the walls and the floor.
GRIME = (82, 74, 64)        # dark greasy dirt: low on the walls, where people walk, in narrow corners
DUST = (170, 162, 147)      # grey dust that nobody sweeps up
EARTH = (110, 91, 71)       # brown dried dirt: runs, old stains, patches at the bases
BARE = (148, 145, 138)      # the wall where the paint is gone
RUST = (118, 68, 38)        # steel that lost its paint
OIL = (38, 33, 28)          # old oil with dust in it, below the seals of the pumps
# How much of the paint they cover at most, 0 to 1. One picture is on many copies, so these stay soft.
PUMP_DIRT = {'dust': 0.50, 'grime': 0.55, 'rust': 0.80, 'oil': 0.80}
PIPE_DIRT = {'dust': 0.62, 'rust': 0.88, 'run': 0.60}
RUST_HIGH, PAINT_THICK = 0.0016, 0.0009  # m, for the bump pictures: the roughness of rust, and the step where paint ends
USED_DIRT = {'dust': 0.55, 'wear': 0.85, 'foot': 0.45}  # tools, barrels, boxes
GENERATOR_DIRT = {'dust': 0.50, 'grime': 0.50, 'rust': 0.70, 'mark': 0.90}


def noise(points, size, seed):
    """Soft random blobs of about this size in m, average 0, spread 1. Follows the shape, so it has no seams."""
    at = np.asarray(points, np.float32) / size
    cell = np.floor(at).astype(np.int64)
    part = at - cell
    part = part * part * (3 - 2 * part)
    table = np.random.default_rng(seed).normal(size=4096).astype(np.float32)
    total = np.zeros(at.shape[:-1], np.float32)
    for corner in np.ndindex(2, 2, 2):
        c = cell + corner
        much = np.where(corner, part, 1 - part).prod(axis=-1)
        total += much * table[(c[..., 0] * 73856093 ^ c[..., 1] * 19349663 ^ c[..., 2] * 83492791) & 4095]
    return total / 0.56


class RustPhoto:
    """Two photos of rusty steel. `grow`: 0 to 1, evenly spread, high where rust starts first. `colour`: of the rust itself,
    with RUST as its average. They give rust sharp, real edges: random blobs look airbrushed from close by."""
    WIDE = 0.6  # m of the model that one photo covers

    def __init__(self, specks, steel):
        specks, steel = specks[::2, ::2], steel[::2, ::2]  # 0.6 mm per pixel, as fine as the models' own pictures
        colourful = (specks.max(axis=2) - specks.min(axis=2)).ravel()
        order = np.empty(colourful.size, np.float32)
        order[np.argsort(colourful, kind='stable')] = np.linspace(0, 1, colourful.size, dtype=np.float32)
        self.grow = order.reshape(specks.shape[:2])
        self.colour = steel / steel.mean(axis=(0, 1)) * np.array(RUST, np.float32) / 255

    def at(self, across, up):
        """Both photos at these places in m."""
        row, column = ((p * len(self.grow) / self.WIDE).astype(np.int64) % len(self.grow) for p in (up, across))
        return self.grow[row, column], self.colour[row, column]

    def on(self, places):
        """Both photos laid over a model, from the side each pixel looks to."""
        side = np.abs(places.normal).argmax(axis=2)
        x, y, z = (places.spot[..., i] for i in range(3))
        return self.at(np.where(side == 0, y, x), np.where(side == 2, y, z))


def specks(much, grow, edge=0.08):
    """Rust with sharp edges that covers this share (0 to 1) of each place."""
    return np.clip((much + grow - 1) / edge, 0, 1)


def cover(picture, layers):
    """Paint the layers (how much: 0 to 1 per pixel, colour: one, or a picture of 0 to 1) over a picture, one after the other."""
    for much, colour in layers:
        much = np.clip(much, 0, 0.95)[..., None]
        colour = colour if np.ndim(colour) == 3 else np.array(colour, np.float32) / 255
        picture = picture * (1 - much) + much * colour
    return picture


class Places:
    """For each pixel of a square picture: its place on the model (m), the direction it looks to, and if it is used."""

    def __init__(self, triangles, uvs, size):
        """triangles: n x 3 corners x 3. uvs: n x 3 corners x 2. Row 0 is the bottom of the picture, as in Blender."""
        self.spot = np.zeros((size, size, 3), np.float32)
        self.normal = np.zeros((size, size, 3), np.float32)
        self.used = np.zeros((size, size), bool)
        self.triangles = triangles
        for corners, uv in zip(triangles, uvs):
            a, b, c = (uv - np.floor(uv.min(axis=0) + 1e-4)) * size
            double = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if abs(double) < 1e-6:
                continue
            (x0, y0), (x1, y1) = np.floor(np.minimum(np.minimum(a, b), c)).astype(int) - 1, np.ceil(np.maximum(np.maximum(a, b), c)).astype(int) + 1
            y, x = np.mgrid[max(y0, 0):min(y1, size), max(x0, 0):min(x1, size)]
            s = ((x + 0.5 - a[0]) * (c[1] - a[1]) - (y + 0.5 - a[1]) * (c[0] - a[0])) / double
            t = ((b[0] - a[0]) * (y + 0.5 - a[1]) - (b[1] - a[1]) * (x + 0.5 - a[0])) / double
            edge = 1.5 / max(abs(double) ** 0.5, 1)  # a little over the edge, so no clean line stays there
            inside = (s >= -edge) & (t >= -edge) & (s + t <= 1 + edge)
            y, x, s, t = y[inside], x[inside], s[inside, None], t[inside, None]
            across = np.cross(corners[1] - corners[0], corners[2] - corners[0])
            self.spot[y, x] = corners[0] + s * (corners[1] - corners[0]) + t * (corners[2] - corners[0])
            self.normal[y, x] = across / max(np.linalg.norm(across), 1e-12)
            self.used[y, x] = True

    def tight(self, reach=0.05, rays=16, step=4, inside=False):
        """How closed in each place is, 0 to 1: high in corners, around bolts and behind flanges, where dirt stays.
        inside: looks along the surface from 1.5 mm below it, so it is high at the edges that stick out, where paint wears off."""
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree
        tree = BVHTree.FromPolygons([tuple(p) for p in self.triangles.reshape(-1, 3).tolist()],
                                    [(i, i + 1, i + 2) for i in range(0, 3 * len(self.triangles), 3)])
        rng = np.random.default_rng(1)
        ways = rng.normal(size=(rays, 3))
        ways /= np.linalg.norm(ways, axis=1, keepdims=True)
        spots, normals, used = (a[step // 2::step, step // 2::step] for a in (self.spot, self.normal, self.used))
        small = np.zeros(used.shape, np.float32)
        for y, x in zip(*np.nonzero(used)):
            normal = normals[y, x]
            start = Vector(spots[y, x] + (-0.0015 if inside else 0.002) * normal)
            way = ways - (ways @ normal)[:, None] * normal if inside else ways + 1.05 * normal
            small[y, x] = sum(tree.ray_cast(start, Vector(w), reach)[0] is not None for w in way.tolist()) / rays
        # Fill the pixels between the islands from their neighbours, then make it as large as the picture.
        weight = used.astype(np.float32)
        def soft(a):
            for axis in (0, 1):
                a = (np.roll(a, 1, axis) + 2 * a + np.roll(a, -1, axis)) / 4
            return a
        full = np.where(used, soft(small * weight) / np.maximum(soft(weight), 1e-3), 0)
        for _ in range(4):
            near = soft(weight)
            full = np.where(weight > 0, full, soft(full * weight) / np.maximum(near, 1e-3))
            weight = np.maximum(weight, near > 0)
        return np.repeat(np.repeat(full, step, 0), step, 1)


def pump(colour, rough, metal, places, photo):
    """The pump's three pictures with worn paint, dust, rust and oil, and how high the rust stands (m). Zero: middle of the floor side; the pipe ends are at
    the top (y 0.575) and at y 0.745, the shaft leaves the pump at y 0.2, the motor is at y below 0."""
    spot, up = places.spot, np.clip(places.normal[..., 2], 0, 1)
    y, z = spot[..., 1], spot[..., 2]
    fine, soft, wide = noise(spot, 0.012, 1), noise(spot, 0.04, 2), noise(spot, 0.15, 3)
    tight = places.tight(step=8)
    grow, rusty = photo.on(places)
    # The download has grey chips all over, in the photos the paint is whole. So some places keep them, as rust, and the
    # rest is painted over.
    grey = np.clip((0.36 - (colour.max(axis=2) - colour.min(axis=2))) / 0.12, 0, 1)
    paint = np.median(colour[places.used & (grey < 0.1)], axis=0)
    chips = grey * places.used
    kept = chips * np.clip(1.5 * (0.7 * soft + 0.7 * wide + 2 * tight - 0.5), 0, 1)
    over = (0.9 * (chips - kept))[..., None]
    colour = colour * (1 - over) + over * paint * (0.9 + 0.2 * grow[..., None])

    rims = np.maximum(np.exp(-np.abs(z - 0.677) / 0.012), np.exp(-np.abs(y - 0.735) / 0.012))
    low = np.exp(-z / 0.022)
    rust = np.clip(1.5 * tight + 0.7 * rims + 0.8 * low - 0.75 + 0.28 * soft + 0.22 * wide + 0.12 * fine, 0, 1)
    halo, rust = 0.3 * rust, np.maximum(specks(0.85 * rust, grow), 0.8 * kept)
    grime = np.clip(1.3 * tight - 0.15 + 0.2 * soft, 0, 1)
    dust = up ** 1.5 * np.clip(0.75 + 0.3 * wide + 0.2 * soft + 0.5 * (grow - 0.5), 0.05, 1.2)
    near = np.exp(-0.5 * ((y - 0.23) / 0.075) ** 2) * (z < 0.37)
    streaks = noise(np.stack([0 * y, y, 0.1 * z], axis=-1), 0.014, 4)
    oil = near * np.clip(0.55 + 0.45 * up + 0.3 * soft + 0.35 * streaks * (up < 0.5), 0, 1.2) * np.clip(1.25 - z / 0.35, 0.2, 1)
    oil = np.clip((oil - 0.45 + 0.35 * (grow - 0.5)) / 0.3, 0, 1)
    colour = cover(colour, [(PUMP_DIRT['dust'] * dust, DUST), (PUMP_DIRT['grime'] * grime, GRIME),
                            (halo, EARTH), (PUMP_DIRT['rust'] * rust, rusty), (PUMP_DIRT['oil'] * oil, OIL)])
    dull = np.clip(np.maximum.reduce([dust, rust, 0.7 * grime]), 0, 1)
    rough = np.clip(rough + (0.92 - rough) * dull, 0, 1)
    return colour, rough * (1 - 0.3 * np.clip(oil, 0, 1)), metal * (1 - np.clip(np.maximum(dull, 0.8 * chips), 0, 1)), rust_height(rust, rusty)


def rust_height(rust, rusty):
    """How high the surface stands in m: paint is gone where rust is, and the rust itself is rough like its photo."""
    light = rusty.mean(axis=2)
    return rust * (RUST_HIGH * np.clip(light / light.mean() - 1, -1, 1.5) - PAINT_THICK)


def with_bumps(bumps, height, places):
    """The bump picture (0 to 1, OpenGL kind) with this height (m) added. Row 0 is the bottom, as in Places."""
    step = np.linalg.norm(np.roll(places.spot, -1, 1) - places.spot, axis=2)
    step = np.median(step[places.used & np.roll(places.used, -1, 1)])  # m from one pixel to the next
    slopes = []
    for axis in (1, 0):
        inside = places.used & np.roll(places.used, 1, axis) & np.roll(places.used, -1, axis)
        slopes.append((np.roll(height, -1, axis) - np.roll(height, 1, axis)) / (2 * step) * inside)
    way = bumps * 2 - 1
    way = np.dstack([way[..., 0] - slopes[0] * way[..., 2], way[..., 1] - slopes[1] * way[..., 2], way[..., 2]])
    return way / np.maximum(np.linalg.norm(way, axis=2, keepdims=True), 1e-6) / 2 + 0.5


def fittings(colour, rough, metal, much, places, photo):
    """Small steel parts: grime in corners, dust on top, rust at edges and low down. much: how dirty each place may get, 0 to 1.
    Returns colour, roughness, metalness and height (m)."""
    spot, up = places.spot, np.clip(places.normal[..., 2], 0, 1)
    soft, wide = noise(spot, 0.02, 61), noise(spot, 0.08, 62)
    tight = places.tight(reach=0.02, step=8)
    grow, rusty = photo.on(places)
    rust = much * specks(np.clip(0.60 * tight + 0.35 * np.exp(-spot[..., 2] / 0.02) - 0.05 + 0.13 * soft + 0.10 * wide, 0, 0.7), grow)
    colour = colour * (1 + much * np.clip(0.30 * (grow - 0.5) + 0.07 * soft + 0.06 * wide, -0.3, 0.3))[..., None]  # old steel is never even
    grime = much * np.clip(1.1 * tight - 0.1 + 0.15 * soft, 0, 1)
    dust = much * up ** 1.5 * np.clip(0.7 + 0.3 * wide + 0.5 * (grow - 0.5), 0.05, 1.1)
    colour = cover(colour, [(PUMP_DIRT['dust'] * dust, DUST), (PUMP_DIRT['grime'] * grime, GRIME), (PUMP_DIRT['rust'] * rust, rusty)])
    dull = np.clip(np.maximum.reduce([dust, rust, 0.7 * grime]), 0, 1)
    return colour, rough + (0.92 - rough) * dull, metal * (1 - dull), rust_height(rust, rusty)


def used_thing(colour, rough, metal, places, photo, dust=1.0, wear=1.0):
    """A tool, barrel or box: grey dust on what looks up, paint gone at its edges, brown dirt at its foot. Its shape stays as it is.
    dust and wear: how much, 1 is usual. Returns colour, roughness, metalness."""
    spot, up = places.spot, np.clip(places.normal[..., 2], 0, 1)
    soft, wide = noise(spot, 0.03, 71), noise(spot, 0.12, 72)
    grow, rusty = photo.on(places)
    edge = places.tight(reach=0.010, step=8, inside=True)
    worn = wear * USED_DIRT['wear'] * specks(np.clip(0.9 * edge - 0.12 + 0.16 * soft + 0.14 * wide, 0, 0.75), grow, 0.12)
    lying = dust * USED_DIRT['dust'] * up ** 2 * np.clip(0.75 + 0.25 * wide + 0.15 * soft + 0.6 * (grow - 0.5), 0.05, 1.2)
    foot = USED_DIRT['foot'] * np.exp(-spot[..., 2] / 0.05) * np.clip(0.7 + 0.3 * soft + 0.8 * (grow - 0.5), 0, 1.2)
    steel = 0.45 * rusty + 0.55 * np.array(BARE, np.float32) / 255 * (0.55 + 0.5 * grow[..., None])
    colour = cover(colour, [(worn, steel), (foot, EARTH), (lying, DUST)])
    dull = np.clip(np.maximum(1.4 * lying, foot), 0, 1)
    rough = rough + (0.55 - rough) * worn
    return colour, rough + (0.93 - rough) * dull, metal * (1 - dull)


def generator(colour, rough, places, photo):
    """Dust, dirt in corners and rust low down. It stands there only once, so it also gets single strong spots with a run below."""
    spot, up = places.spot, np.clip(places.normal[..., 2], 0, 1)
    fine, soft, wide = noise(spot, 0.012, 21), noise(spot, 0.05, 22), noise(spot, 0.2, 23)
    tight = places.tight(step=8)
    grow, rusty = photo.on(places)
    low = np.exp(-spot[..., 2] / 0.03)
    rust = np.clip(1.4 * tight + 0.9 * low - 0.8 + 0.3 * soft + 0.25 * wide + 0.12 * fine, 0, 1)
    dust = up ** 1.5 * np.clip(0.75 + 0.3 * wide + 0.2 * soft + 0.5 * (grow - 0.5), 0.05, 1.2)
    marks = np.zeros_like(low)
    rng = np.random.default_rng(24)
    open_places = np.argwhere(places.used & (np.abs(places.normal[..., 2]) < 0.5) & (spot[..., 2] > 0.15))
    for row, column in open_places[rng.integers(0, len(open_places), 14)] if len(open_places) else ():
        away = spot - spot[row, column]
        size = rng.uniform(0.03, 0.065)
        far = np.linalg.norm(away, axis=-1) / size * (1 + 0.25 * soft + 0.1 * fine)
        below = -away[..., 2] / rng.uniform(0.12, 0.3)
        run = np.exp(-0.5 * (np.hypot(away[..., 0], away[..., 1]) / (0.3 * size)) ** 2) * (below > 0) * np.clip(1 - below, 0, 1) * 0.6
        marks = np.maximum.reduce([marks, specks(np.clip(1.9 - 1.2 * far, 0, 1), grow), run * (0.6 + 0.4 * grow)])
    grime = np.clip(1.2 * tight - 0.15 + 0.2 * soft, 0, 1)
    halo, rust = 0.3 * rust, specks(0.85 * rust, grow)
    colour = cover(colour, [(GENERATOR_DIRT['dust'] * dust, DUST), (GENERATOR_DIRT['grime'] * grime, GRIME),
                            (halo, EARTH), (GENERATOR_DIRT['rust'] * rust, rusty), (GENERATOR_DIRT['mark'] * marks, rusty)])
    return colour, np.clip(rough + (0.92 - rough) * np.clip(np.maximum.reduce([dust, rust, marks]), 0, 1), 0, 1)


STRIPS = (('lying', 2.0), ('lying', 0.7), ('standing', 2.0), ('standing', 0.7))  # and the length in m each is made for
TUBE = 0.067  # m, radius of a blue pipe


def resized(picture, high, wide):
    """The picture (rows x columns x 3) at another size, with straight lines between its pixels."""
    for axis, size in ((0, high), (1, wide)):
        at = np.clip((np.arange(size) + 0.5) * picture.shape[axis] / size - 0.5, 0, picture.shape[axis] - 1)
        low = np.minimum(at.astype(int), picture.shape[axis] - 2)
        part = (at - low).reshape((-1, 1, 1) if axis == 0 else (1, -1, 1)).astype(np.float32)
        picture = np.take(picture, low, axis) * (1 - part) + np.take(picture, low + 1, axis) * part
    return picture


def tube_strip(picture, length, high, wide, bumps=False):
    """The pipe as it is in the download (2048 pixels), laid out for one strip. There, one half of the pipe stands for both halves."""
    def part(u0, u1, v0, v1):
        n = len(picture)
        return picture[round(v0 * n):round(v1 * n), round(u0 * n):round(u1 * n)]
    if length < 1.2:
        half = resized(part(0.007, 0.711, 0.366, 0.548), high // 2, wide)
    else:  # from the middle of the pipe to its end; the first half is the same part turned by 180 degrees
        end = resized(part(0.012, 0.532, 0.779, 0.961), high // 2, wide // 2)
        start = end[::-1, ::-1]
        if bumps:  # turned, so its slopes swap sign
            start = np.concatenate([1 - start[..., :2], start[..., 2:]], axis=2)
        half = np.concatenate([start, end], axis=1)
    return np.concatenate([half, half])


def tubes(painted, shine, bumps, photo, size=2048):
    """One picture with four strips for the straight blue pipes: along the pipe from left (top) to right, once around from
    the bottom of the strip to its top. In the middle of a lying strip is the upper side of the pipe. painted, shine, bumps:
    pictures of the download, already blue. Returns colour, roughness, bumps."""
    high = size // len(STRIPS)
    colours, roughs = [], []
    for k, (way, length) in enumerate(STRIPS):
        s, a = np.meshgrid((np.arange(size) + 0.5) / size * length, (np.arange(high) + 0.5) / high * 2 * np.pi)
        rng = np.random.default_rng(40 + k)
        spot = np.stack([TUBE * np.cos(a), TUBE * np.sin(a), s + 5 * k], axis=-1)
        fine, soft, wide = noise(spot, 0.008, 31), noise(spot, 0.035, 32), noise(spot, 0.15, 33)
        grow, rusty = photo.at(s + 0.37 * k, a * TUBE + 0.29 * k)
        end = np.minimum(s, length - s)
        joint = np.clip(1.5 * np.exp(-end / 0.022) - 0.25 + 0.3 * soft + 0.15 * fine, 0, 1)
        rust = np.clip(0.012 + 0.015 * wide + 0.35 * np.exp(-end / 0.03) * (1 + 0.5 * soft + 0.5 * wide), 0, 0.8)  # share of the place
        if way == 'lying':
            up = -np.cos(a)
            dust = np.clip(up, 0, 1) ** 1.3 * np.clip(0.8 + 0.3 * wide + 0.2 * soft + 0.5 * (grow - 0.5), 0.05, 1.3)
            below = np.clip(-up, 0, 1) ** 4  # water hangs below the pipe before it falls
            runs = below * np.clip(0.35 * wide + 0.35 * soft + 0.1 + 0.8 * np.exp(-end / 0.08), 0, 1)
        else:
            dust = np.exp(-(length - s) / 0.03) * np.clip(0.8 + 0.3 * soft, 0, 1)  # on the lower flange
            runs = np.zeros_like(s)
            for _ in range(9):
                middle, wide_run, long = rng.uniform(0, 2 * np.pi), rng.uniform(0.02, 0.07), rng.uniform(0.1, 0.45) * length
                turn = (a - middle - 0.05 * np.sin(9 * s + middle) + np.pi) % (2 * np.pi) - np.pi
                runs = np.maximum(runs, rng.uniform(0.4, 1) * np.exp(-0.5 * (turn / wide_run) ** 2) * np.clip(1 - s / long, 0, 1) ** 0.7)
        halo, rust = 0.3 * rust, np.maximum(specks(rust, grow), specks(0.8 * joint, grow, 0.3))
        base = tube_strip(painted, length, high, size)
        colours.append(cover(base, [(PIPE_DIRT['dust'] * dust, DUST), (PIPE_DIRT['run'] * runs * np.clip(1 + 0.2 * soft, 0.5, 1.4), EARTH),
                                    (halo, EARTH), (PIPE_DIRT['rust'] * rust, rusty)]))
        own = tube_strip(shine, length, high, size)[..., 0]
        roughs.append(own + (0.9 - own) * np.clip(np.maximum.reduce([dust, runs, rust]), 0, 1))
    return (np.clip(np.concatenate(colours), 0, 1), np.concatenate(roughs),
            np.concatenate([tube_strip(bumps, length, high, size, bumps=True) for _, length in STRIPS]))
