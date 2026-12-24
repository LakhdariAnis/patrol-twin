#!/usr/bin/env python3
"""Can the robot's camera see every fault from the route of its own run? Only about the camera: no detector is used.

  check_visible.py spots <run>     writes the run file with the faults and the one without, prints the camera places
  check_visible.py measure <run>   compares the two sets of pictures, writes result.json
  check_visible.py table           the table of all faults and the page with their best views; exit code 1 when one fails

<run>: a run with faults from config/run_list.yaml, or `hidden`: a toolbox behind the generator, the test of this
check. Started by scripts/check_visible.sh. Needs the image ros2_car:jazzy, see README.md.

Both pictures of a place are taken from exactly the same spot with the same light, so every pixel that differs comes
from a fault. The depth picture tells where a pixel lies in the room: it counts only when that is inside the box of
the fault, before or after. So its shadow, and other faults in the picture, do not count.
"""
import json
import math
import sys

import cv2
import numpy as np
import yaml
from make_run import ROOT, make_run, text, with_faults

WIDE, TOTAL, PLACES = 20, 200, 3  # pixels, pixels, places: the alarm needs 3 views that agree
APART = 0.20, 10                  # metres or degrees between two places
DIFFERENT = 10                    # of 255: about 3 times the strongest camera noise of a run (3.5)
MARGIN = 0.03                     # m around the box of a fault
STEP, TURN = 0.5, 15              # a place every so many metres along the route, and degrees in each full turn
MOST, MOST_PIECE = 12, 4          # places tried per fault: the nearest ones, and at most so many on one side or in one corner
WIDTH, HEIGHT, FOV = 1280, 960, 1.396    # the camera in high mode, urdf/ros2_car.urdf.xacro
FORWARD, UP = 0.24, 0.481                # m, the camera in front of the middle of the robot and above the floor
FOCAL = WIDTH / 2 / math.tan(FOV / 2)
# Behind the generator for a robot on the south side (y below 1 m), in the open for one on the north side.
HIDDEN = {'name': 'hidden_toolbox', 'type': 'tool', 'use': 'test', 'run': 'hidden', 'zone': 'quiet', 'place': [2.95, 4.08, 0.15],
          'size': [0.36, 0.46, 0.30], 'model': 'toolbox', 'pose': [2.95, 4.08, 0, 0, 0, 110]}
SOUTH, HIDDEN_SEED = 1.0, 207
PICTURES = ROOT / 'ws/data/room'


def run_of(name):
    """The run with its faults."""
    config = yaml.safe_load((ROOT / 'config/runs.yaml').read_text())
    if name == 'hidden':
        return {**make_run(HIDDEN_SEED, 'test', config), 'faults': [HIDDEN]}
    entry, = (r for r in yaml.safe_load((ROOT / 'config/run_list.yaml').read_text())['runs'] if r['name'] == name)
    return with_faults(make_run(entry['seed'], entry['kind'], config), entry['faults'])


def camera(spot):
    x, y, yaw = spot
    return np.array([x + FORWARD * math.cos(math.radians(yaw)), y + FORWARD * math.sin(math.radians(yaw)), UP])


def apart(a, b):
    turn = abs((a[2] - b[2] + 180) % 360 - 180)
    return math.dist(a[:2], b[:2]) >= APART[0] or turn >= APART[1]


def route_spots(corners):
    """{name: (x, y, yaw in degrees)} along the closed route, looking ahead, and in the full turn at each corner."""
    spots = {}
    for i, end in enumerate(corners):
        a, b = (corners[i - 1]['x'], corners[i - 1]['y']), (end['x'], end['y'])
        yaw, count = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])), int(math.dist(a, b) / STEP)
        for k in range(count):  # not at the corners: the turns are there
            t = (k + 0.5) / count
            spots[f'side{i + 1}_{k:02}'] = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), yaw
        if end.get('spin'):
            spots.update({f'corner{i + 1}_{turn:03}': (*b, turn) for turn in range(0, 360, TURN)})
    return spots


def pick(spots, fault):
    """The names of the nearest places that look towards the fault, spread over the sides and corners."""
    x, y, _ = fault['place']

    def off(spot):
        eye = camera(spot)
        return abs((math.degrees(math.atan2(y - eye[1], x - eye[0])) - spot[2] + 180) % 360 - 180)
    found, used = [], {}
    for _, _, name in sorted((round(math.dist(camera(s)[:2], (x, y)), 1), off(s), n) for n, s in spots.items() if off(s) < 36):
        piece = name.split('_')[0]
        if len(found) < MOST and used.get(piece, 0) < MOST_PIECE:
            found.append(name)
            used[piece] = used.get(piece, 0) + 1
    return found


def places_for(run):
    """{fault: names of the places to try}, and all places of the route."""
    spots = route_spots(run['drive']['route'])
    if run['faults'] == [HIDDEN]:  # as many from the south side as from the others
        south = {n: s for n, s in spots.items() if s[1] < SOUTH}
        return {HIDDEN['name']: pick(south, HIDDEN) + pick({n: s for n, s in spots.items() if n not in south}, HIDDEN)}, spots
    return {f['name']: pick(spots, f) for f in run['faults']}, spots


def in_box(depth, spot, fault):
    """Which pixels show a point of the room inside the box of the fault."""
    right, down = np.meshgrid((np.arange(WIDTH) + 0.5 - WIDTH / 2) / FOCAL, (np.arange(HEIGHT) + 0.5 - HEIGHT / 2) / FOCAL)
    eye, yaw = camera(spot), math.radians(spot[2])
    ahead = np.where(np.isfinite(depth), depth, 1e6)
    room = (eye[0] + ahead * (math.cos(yaw) + right * math.sin(yaw)),
            eye[1] + ahead * (math.sin(yaw) - right * math.cos(yaw)), eye[2] - ahead * down)
    return np.logical_and.reduce([abs(v - m) <= s / 2 + MARGIN for v, m, s in zip(room, fault['place'], fault['size'])])


def measure(before, after, spot, fault):
    """(width of the widest piece, all pixels, box in the picture) of what the fault changes. before, after: colour, depth."""
    differs = cv2.absdiff(before[0], after[0]).max(axis=2) >= DIFFERENT
    mask = (differs & (in_box(before[1], spot, fault) | in_box(after[1], spot, fault))).astype(np.uint8)
    if not mask.any():
        return 0, 0, None
    # Pieces up to 2 pixels apart are one: a tool can have the same colour as the floor in some pixels.
    _, _, pieces, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask, np.ones((3, 3), np.uint8)))
    wide = max(pieces[1:, cv2.CC_STAT_WIDTH]) - 2
    return int(wide), int(mask.sum()), [int(v) for v in cv2.boundingRect(mask)]


def seen(views):
    """The views that are large enough."""
    return [v for v in views if v['wide'] >= WIDE and v['total'] >= TOTAL]


def passes(views):
    chosen = []
    for view in seen(views):
        if all(apart(view['spot'], other) for other in chosen):
            chosen.append(view['spot'])
    return len(chosen) >= PLACES


def selftest():
    def view(x, yaw, wide=WIDE, total=TOTAL):
        return {'spot': (x, 0, yaw), 'wide': wide, 'total': total}
    two = [view(0, 0), view(0.2, 0)]
    assert passes([*two, view(0, 350)]) and not passes(two)
    assert not passes([*two, view(0, 350, wide=WIDE - 1)]) and not passes([*two, view(0, 350, total=TOTAL - 1)])
    assert not passes([*two, view(0.1, 5)])  # too near to the first
    # A square of 20 x 20 cm on a wall 2 m in front of the camera. A nearer wall hides it.
    fault = {'place': [2 + FORWARD, 0, UP], 'size': [0, 0.2, 0.2]}
    white, wall = np.full((HEIGHT, WIDTH, 3), 255, np.uint8), np.full((HEIGHT, WIDTH), 2, np.float32)
    wide, total, _ = measure((white, wall), (white * 0, wall), (0, 0, 0), fault)
    assert abs(wide - FOCAL * (0.1 + MARGIN)) < 3 and total == wide ** 2, (wide, total)
    assert measure((white, wall / 2), (white * 0, wall / 2), (0, 0, 0), fault)[1] == 0
    assert measure((white, wall), (white, wall), (0, 0, 0), fault)[1] == 0


def folders(name):
    """The pictures without and with the faults."""
    return PICTURES / f's210_{name}_healthy', PICTURES / f's210_{name}'


def print_spots(name):
    run = run_of(name)
    out = ROOT / 'ws/data/runs'
    out.mkdir(parents=True, exist_ok=True)
    (out / f's210_{name}.yaml').write_text(text(run))
    (out / f's210_{name}_healthy.yaml').write_text(text({k: v for k, v in run.items() if k != 'faults'}))
    tried, spots = places_for(run)
    names = set().union(*tried.values())
    print(*(f'{n}:{x:.3f},{y:.3f},{yaw:.2f}' for n, (x, y, yaw) in spots.items() if n in names))


def measure_run(name):
    run, (healthy, faulty) = run_of(name), folders(name)
    # The places as they were given to look_test.py, rounded.
    spots = {n: tuple(float(v) for v in where.split(',')) for n, where in
             (s.split(':') for s in (faulty / 'spots.txt').read_text().split())}
    result = {f['name']: {'fault': f, 'views': []} for f in run['faults']}
    tried, _ = places_for(run)
    for spot_name, spot in spots.items():
        before, after = ((cv2.imread(str(f / f'{spot_name}.png')), np.load(f / f'{spot_name}_depth.npy')) for f in (healthy, faulty))
        for fault in run['faults']:
            if spot_name in tried[fault['name']]:
                wide, total, box = measure(before, after, spot, fault)
                result[fault['name']]['views'].append({
                    'name': spot_name, 'spot': spot, 'wide': wide, 'total': total, 'box': box,
                    'metres': round(math.dist(camera(spot), fault['place']), 2)})
    (faulty / 'result.json').write_text(json.dumps(result))
    for fault, found in result.items():
        print(f'{name}: {fault} large enough at {len(seen(found["views"]))} of {len(found["views"])} places')


def tile(run, fault, views, size=(300, 225)):
    """The best view without and with the fault, cut out around it, with a frame."""
    def whole(view):
        x, y, w, h = view['box']
        return min(x, y, WIDTH - x - w, HEIGHT - y - h) > 0
    best = max((v for v in views if v['box']), key=lambda v: (whole(v), v['total']))  # not cut off by the edge
    x, y, w, h = best['box']
    wide = min(max(2.2 * w, 2.2 * h * 4 / 3, 240), WIDTH)
    high = wide * 3 / 4
    left, top = (int(np.clip(m - s / 2, 0, most - s)) for m, s, most in ((x + w / 2, wide, WIDTH), (y + h / 2, high, HEIGHT)))
    sides = []
    for folder in folders(run):
        cut = cv2.imread(str(folder / f'{best["name"]}.png'))[top:top + int(high), left:left + int(wide)]
        cut, scale = cv2.resize(cut, size, interpolation=cv2.INTER_AREA if wide > size[0] else cv2.INTER_CUBIC), size[0] / wide
        a, b = ((int((px - left) * scale) + d, int((py - top) * scale) + d) for px, py, d in ((x, y, -5), (x + w, y + h, 5)))
        sides.append(cv2.rectangle(cut, a, b, (0, 220, 255), 2, cv2.LINE_AA))
    label = np.full((44, 2 * size[0] + 4, 3), 255, np.uint8)
    for line, row in ((fault, 17), (f'{best["metres"]:.1f} m, {best["wide"]} pixels wide, {best["total"]} in total', 36)):
        cv2.putText(label, line, (4, row), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    return np.vstack([label, np.hstack([sides[0], np.full((size[1], 4, 3), 255, np.uint8), sides[1]])])


def views_of(fault):
    path = folders(fault['run'])[1] / 'result.json'
    found = json.loads(path.read_text()).get(fault['name']) if path.exists() else None
    if not found or found['fault'] != fault:
        raise SystemExit(f'No pictures of {fault["name"]} as it is now. Run ./scripts/check_visible.sh {fault["run"]}')
    return found['views']


def table():
    print('| Fault | Type | Zone | Run | Large enough at | Widest | Most pixels | Nearest | |\n|---|---|---|---|---|---|---|---|---|')

    def row(fault, views, label=''):
        fine = seen(views)
        wide, total = (max(v[k] for v in views) for k in ('wide', 'total'))
        nearest = f'{min(v["metres"] for v in fine):.1f} m' if fine else '-'
        print(f'| `{fault["name"]}`{label} | {fault["type"]} | {fault["zone"]} | {fault["run"]} | {len(fine)} of {len(views)} places | '
              f'{wide} | {total} | {nearest} | {"ok" if passes(views) else "FAIL"} |')
        return passes(views)
    tiles, good = [], True
    faults = yaml.safe_load((ROOT / 'config/faults.yaml').read_text())['faults']
    for fault in faults:
        views = views_of(fault)
        good &= row(fault, views)
        if any(v['total'] for v in views):
            tiles.append(tile(fault['run'], fault['name'], views))
    views = views_of(HIDDEN)
    south = [v for v in views if v['spot'][1] < SOUTH]
    hidden = not row(HIDDEN, south, ', from the south side')
    shown = row(HIDDEN, [v for v in views if v not in south], ', from the other sides')
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % 3)
    tiles = [cv2.copyMakeBorder(t, 5, 5, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    page = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite(str(PICTURES / 's210_all_faults.jpg'), page, [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(f'\n{len(faults)} faults. Limits: {WIDE} pixels wide, {TOTAL} in total, at {PLACES} places. '
          f'The toolbox behind the generator {"fails, as it must" if hidden else "PASSES: THE CHECK IS WRONG"}'
          f'{"" if shown else "; BUT IT IS NOT SEEN FROM THE OTHER SIDES: is it there?"}')
    return 0 if good and hidden and shown else 1


if __name__ == '__main__':
    selftest()
    job, *args = sys.argv[1:]
    sys.exit({'spots': print_spots, 'measure': measure_run, 'table': table}[job](*args))
