#!/usr/bin/env python3
"""Shows the map of the room: what the lidar does not see, pictures, and a video. No simulation needed.

  map_report.py missing                    table of the things that stand (partly) on free floor of the map
  map_report.py pictures <out> <drive>...  missing.png, map.png, errors.png of the drives in ws/data/room_map/
  map_report.py frames <out> <drive>       pictures of a video: the map grows, then the robot finds itself on it

Runs in the image ros2_car:jazzy, see README.md. --map <name> takes another map than pump_room.

The robot trusts the map: white is free floor. So for each thing between the floor and the robot's roof this counts
how much of its outline, seen from above, is white. The lidar looks only at 0.68 m, so low things stay white.
"""
import argparse
import functools
import pathlib
import sys

import cv2
import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'ws/src/ros2_car_bringup/scripts'))
from check_position import errors  # noqa: E402
from check_route import matrix, shapes  # noqa: E402
from run_world import load  # noqa: E402

PACKAGE = ROOT / 'ws/src/ros2_car_description'
FLOOR, ROOF = 0.02, 0.78  # m; flatter things are paint, higher ones pass over the robot (0.7 m) with some room
FINE = 5  # small squares per map square and side, so 1 cm
FREE_AREA, FREE_SHARE = 0.02, 0.1  # m2, share of the outline; less white is only the edge of a map square
INK, SOFT, BLUE, ORANGE = '#191919', '#666666', '#257de0', '#f47230'


def read_map(name):
    """(picture with south at the bottom row 0, metres per square, x and y of its corner)."""
    facts = yaml.safe_load((ROOT / f'maps/{name}.yaml').read_text())
    picture = cv2.imread(str(ROOT / 'maps' / facts['image']), cv2.IMREAD_GRAYSCALE)
    return picture[::-1], facts['resolution'], facts['origin'][:2]


def things():
    """{name: (shapes seen from above of its parts at robot height, its highest point)}. A shape is a triangle of its
    mesh, or the outline of a plain box or cylinder."""
    from test_run_world import mesh_triangles
    world, found = load(str(PACKAGE / 'worlds/pump_room.sdf')).find('world'), {}
    triangles_of = functools.cache(mesh_triangles)
    parts = {}
    for label, points in shapes(world, str(PACKAGE / 'models')):
        parts.setdefault(label.split(' (')[0], []).append(points[None])
    for item in world.iter('include'):
        turn = matrix(item.find('pose'))
        try:
            meshes = triangles_of(item.findtext('uri').split('/')[-1])
        except ValueError:  # pump and console have another file format: their box to bump into is used
            continue
        parts[item.findtext('name')] = [(p @ turn[:3, :3].T + turn[:3, 3])[corners] for p, corners in meshes]
    for name, groups in parts.items():
        if name in ('walls', 'yard', 'floor', 'floor_finish', 'factory', 'water_tower'):
            continue
        flat = []
        for g in groups:
            here = g[(g[..., 2].max(1) > FLOOR) & (g[..., 2].min(1) < ROOF)]
            flat += [cv2.convexHull(p.astype(np.float32))[:, 0] for p in here[..., :2]]
        if flat:
            found[name] = flat, max(g[..., 2].max() for g in groups)
    return found


def missing(name):
    """[(white m2, share of the outline, name, highest point, what is white)], the largest first."""
    picture, size, corner = read_map(name)
    white, found = cv2.resize(picture, None, fx=FINE, fy=FINE, interpolation=cv2.INTER_NEAREST) == 254, []
    for thing, (flat, high) in things().items():
        inside = np.zeros(white.shape, np.uint8)
        for shape in flat:
            cv2.fillConvexPoly(inside, np.round((shape - corner) / size * FINE - 0.5).astype(np.int32), 1)
        free, area = (inside > 0) & white, (size / FINE) ** 2
        if free.sum() * area > FREE_AREA and free.sum() / inside.sum() > FREE_SHARE:
            found.append((free.sum() * area, free.sum() / inside.sum(), thing, high, free))
    return sorted(found, key=lambda f: -f[0])


def axes_with_map(plt, picture, size, corner, **kind):
    fig, ax = plt.subplots(figsize=(10, 8.6), dpi=130, **kind)
    show_map(ax, picture, size, corner)
    ax.set(xlim=(-2.4, 10), ylim=(-2.4, 8.2), aspect='equal', xlabel='x (m)', ylabel='y (m)')
    ax.tick_params(colors=SOFT)
    for side in ax.spines.values():
        side.set_visible(False)
    return fig, ax


def show_map(ax, picture, size, corner):
    high, wide = picture.shape
    return ax.imshow(picture, cmap='gray', vmin=0, vmax=254, origin='lower', interpolation='nearest',
                     extent=(corner[0], corner[0] + wide * size, corner[1], corner[1] + high * size))


def pictures(name, out, drives):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = {d: np.loadtxt(ROOT / 'ws/data/room_map' / d / 'position.txt') for d in drives}
    first = rows[drives[0]]

    fig, ax = axes_with_map(plt, *read_map(name))
    ax.plot(first[:, 1], first[:, 2], color=BLUE, lw=5, alpha=0.45, label='true path (Gazebo)')
    ax.plot(first[:, 4], first[:, 5], color=ORANGE, lw=1.5, label="the robot's own idea (AMCL)")
    ax.plot(0, 0, 'o', color=INK, ms=9)
    ax.annotate('start', (0, 0), (0.2, -0.45), color=INK, fontsize=12)
    for text, x, y in (('pumps', 3, 7.35), ('generator and pipes', 3.3, 3.85), ('tanks', -1.6, 5.1), ('panels', 9.25, 0.35),
                       ('desk', 9.1, 5.95), ('barrels', -1.4, 0.15), ('compressor', -1.5, 3.55), ('rack', 1.6, -1.0),
                       ('tool cart', 3.95, -0.95), ('power boxes', 5.7, -1.35), ('door', 8.1, -1.75), ('console', 8.75, 7.75)):
        ax.text(x, y, text, color=INK, fontsize=11, ha='center', bbox={'fc': 'white', 'ec': 'none', 'alpha': 0.8, 'pad': 1.5})
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False, fontsize=12)
    fig.savefig(out / 'map.png', bbox_inches='tight')

    lost = missing(name)
    fig, ax = axes_with_map(plt, *read_map(name))
    ax.plot(first[:, 1], first[:, 2], color=BLUE, lw=2)
    picture, size, corner = read_map(name)
    for i, (*_, free) in enumerate(lost, 1):
        seen = np.zeros((*free.shape, 4))
        seen[free] = matplotlib.colors.to_rgba(ORANGE)
        ax.imshow(seen, origin='lower', interpolation='nearest', zorder=2,
                  extent=(corner[0], corner[0] + picture.shape[1] * size, corner[1], corner[1] + picture.shape[0] * size))
        y, x = (np.argwhere(free).mean(0) + 0.5) * size / FINE
        ax.text(corner[0] + x, corner[1] + y, str(i), color=INK, fontsize=11, ha='center', va='center', weight='bold', zorder=3)
    ax.set(xlim=(-2.4, 10), ylim=(-2.4, 8.2))
    ax.text(1.02, 0.98, '\n'.join(f'{i}  {thing}' for i, (_, _, thing, *_) in enumerate(lost, 1)), transform=ax.transAxes,
            va='top', color=INK, fontsize=11)
    ax.set_title('Orange: stands there, but (partly) free floor on the map', color=INK, fontsize=13)
    fig.savefig(out / 'missing.png', bbox_inches='tight')

    fig, both = plt.subplots(2, 1, figsize=(10, 6), dpi=130, sharex=True)
    for d, colour in zip(drives, (BLUE, ORANGE)):
        for ax, e, unit in zip(both, errors(rows[d]), ('cm', 'degrees')):
            e = e * 100 if unit == 'cm' else e
            t = rows[d][:, 0] - rows[d][0, 0]
            ax.plot(t, e, color=colour, lw=2, label=d)
            ax.set_ylabel(f'error ({unit})', color=INK)
            ax.grid(axis='y', color='#e5e5e5')
            ax.spines[['top', 'right', 'left']].set_visible(False)
    for ax in both:  # after both drives, or the scale would fit only the first
        ax.set_ylim(bottom=0)
    both[1].set_xlabel('time since the start of the drive (s)', color=INK)
    both[0].legend(loc='lower center', bbox_to_anchor=(0.5, 1), ncol=2, frameon=False, fontsize=12)
    fig.savefig(out / 'errors.png', bbox_inches='tight')


def frames(name, out, drive):
    """<out>/0001.png and so on: about 8 s of mapping, then 12 s of driving, for 15 pictures per second."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    making, finding = (np.load(ROOT / 'ws/data/room_map' / d / 'drive.npz') for d in (name, drive))
    picture, size, corner = read_map(name)
    n = 0

    def scan_points(data, t):
        i = np.abs(data['scan_t'] - t).argmin()
        x, y, yaw = data['rows'][np.abs(data['rows'][:, 0] - data['scan_t'][i]).argmin(), 4:7]
        far, a = data['scans'][i], data['angles'] + yaw
        ok = np.isfinite(far)
        return x + far[ok] * np.cos(a[ok]), y + far[ok] * np.sin(a[ok])

    for data, count, title in ((making, 120, 'The robot draws the map while it drives'),
                               (finding, 180, 'On the saved map: orange = where it thinks it is, blue = where it really is')):
        fig, ax = plt.subplots(figsize=(9.6, 8.4), dpi=80)
        fig.subplots_adjust(0, 0, 1, 0.94)
        image = show_map(ax, picture, size, corner)
        ax.set(xlim=(-2.4, 10), ylim=(-2.4, 8.2), aspect='equal')
        ax.axis('off')
        ax.set_title(title, color=INK, fontsize=13)
        rows = data['rows']
        true, = ax.plot([], [], color=BLUE, lw=5, alpha=0.45)
        own, = ax.plot([], [], color=ORANGE, lw=2)
        body, = ax.plot([], [], 'o', color=ORANGE, ms=13, mec='white', mew=2)
        dots, = ax.plot([], [], '.', color=ORANGE, ms=4)
        note = ax.text(3.8, 1.2, '', color=INK, fontsize=13, ha='center')
        for i in np.linspace(0, len(rows) - 1, count).astype(int):
            if data is making:
                k = max(0, np.searchsorted(data['map_t'], rows[i, 0]) - 1)
                x, y, step = data[f'map_at_{k}']
                grid = data[f'map_{k}']
                image.set_data(np.where(grid < 0, 205, np.where(grid > 50, 0, 254)))
                image.set_extent((x, x + grid.shape[1] * step, y, y + grid.shape[0] * step))
            else:
                true.set_data(rows[:i + 1, 1], rows[:i + 1, 2])
                note.set_text(f'error {errors(rows[i:i + 1])[0][0] * 100:.0f} cm')
            own.set_data(rows[:i + 1, 4], rows[:i + 1, 5])
            body.set_data(rows[i:i + 1, 4], rows[i:i + 1, 5])
            dots.set_data(*scan_points(data, rows[i, 0]))
            n += 1
            fig.savefig(out / f'{n:04d}.png')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('what', choices=('missing', 'pictures', 'frames'))
    parser.add_argument('out', nargs='?', type=pathlib.Path)
    parser.add_argument('drives', nargs='*')
    parser.add_argument('--map', default='pump_room')
    args = parser.parse_args()
    if args.what == 'missing':
        print('| Thing | Highest point | White on the map | Share of its outline |\n|---|---|---|---|')
        for area, share, thing, high, _ in missing(args.map):
            print(f'| `{thing}` | {high:.2f} m | {area:.2f} m2 | {share:.0%} |')
        return
    if not args.out or not args.drives:
        parser.error('give a folder and a drive')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.what == 'pictures':
        pictures(args.map, args.out, args.drives)
    else:
        frames(args.map, args.out, args.drives[0])


if __name__ == '__main__':
    main()
