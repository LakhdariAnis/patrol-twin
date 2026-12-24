#!/usr/bin/env python3
"""Numbers and pictures of recorded patrols. No simulation needed.

  patrol_report.py numbers <folder> [folder]     how near the robot came to things, how wrong its own idea of its
                                                 place was; with two folders also how far the two paths lie apart
  patrol_report.py picture <out.png> <folder>... the driven paths on the map
  patrol_report.py frames <out> <folder>         pictures of a video: what the camera saw, and the path on the map
  patrol_report.py --selftest

<folder> is an unpacked recording of scripts/patrol.sh, or its tar unpacked without depth/. Runs in the image
ros2_car:jazzy, see README.md. The true path comes from Gazebo and is only for these scores. "Nearest distance" is
calculated from that path and the simple shapes of the world file; no sensor measures it.
"""
import pathlib
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'ws/src/ros2_car_bringup/scripts'))
from check_position import driving, errors, wrap  # noqa: E402
from check_route import distance, nearest, nearest_puddles, route_points  # noqa: E402

MODELS = str(ROOT / 'ws/src/ros2_car_description/models')
CAMERA_AHEAD = 0.24  # m, camera_joint in ros2_car.urdf.xacro
CIRCLE = 0.42  # m, the robot's farthest corner from its middle, robot_radius in nav2_params.yaml
VIDEO_FRAMES = 400  # 27 s at 15 per second


def base_places(poses):
    """x, y, yaw of the robot's middle from rows of t, position and quaternion of the camera's optical frame."""
    x, y, z, w = poses[:, 4:8].T
    ahead = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x)], 1)  # the optical z axis, seen from above
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    return np.column_stack([poses[:, 1:3] - CAMERA_AHEAD * ahead, np.arctan2(ahead[:, 1], ahead[:, 0])])


def read(folder):
    """Rows of t, true x y yaw, own x y yaw, one per picture, only while the robot drives."""
    true, own = (np.loadtxt(folder / name) for name in ('groundtruth.txt', 'slam_poses.txt'))
    pictures = sum(1 for _ in open(folder / 'associations.txt'))
    assert len(true) == len(own) == pictures and np.array_equal(true[:, 0], own[:, 0]), f'{folder}: a picture without a place'
    return driving(np.column_stack([true[:, 0], base_places(true), base_places(own)])), pictures


def apart(a, b):
    """Metres from every point of path a to the nearest place on the line through the points of path b."""
    start, step = b[:-1], np.diff(b, axis=0)
    long = np.maximum((step ** 2).sum(1), 1e-12)
    to = a[:, None] - start
    share = np.clip((to * step).sum(-1) / long, 0, 1)
    return np.linalg.norm(to - share[..., None] * step, axis=-1).min(1)


def spread(metres):
    return f'mean {metres.mean() * 100:.1f} cm, 90% under {np.percentile(metres, 90) * 100:.1f}, worst {metres.max() * 100:.1f}'


def numbers(folders):
    paths = []
    for folder in folders:
        rows, pictures = read(folder)
        run = yaml.safe_load((folder / 'run.yaml').read_text())
        world, path = ET.parse(folder / 'world.sdf').getroot().find('world'), rows[:, 1:3]
        paths.append(path)
        metres, degrees = errors(rows)
        beat = np.median(np.diff(rows[:, 0]))
        turn = np.abs(np.degrees(wrap(np.diff(rows[:, 3]))))
        print(f'{folder.name}: seed {run["seed"]}, {pictures} pictures, {rows[-1, 0] - rows[0, 0]:.0f} s and '
              f'{np.hypot(*np.diff(path, axis=0).T).sum():.1f} m of driving')
        for m, name in (*nearest(world, MODELS, path)[:3], *nearest_puddles(world, path)[:1]):
            print(f'  nearest: {m:.3f} m from the middle of the robot, {m - CIRCLE:.3f} m from its circle: {name}')
        print(f'  beside its route line: {spread(apart(path, route_points(run["drive"]["route"], {"x": 0, "y": 0})))}')
        print(f'  own idea of its place: {spread(metres)}; {degrees.mean():.2f} degrees, worst {degrees.max():.2f}')
        print(f'  turn between two pictures ({beat:.2f} s): at most {turn.max():.1f} degrees, {turn.max() / beat / 57.3:.2f} rad/s')
    if len(paths) == 2:
        a, b = paths
        print(f'the two paths apart: {spread(np.r_[apart(a, b), apart(b, a)])}')


def draw_map(ax):
    from map_report import axes_with_map, read_map, show_map  # noqa: F401
    show_map(ax, *read_map('pump_room'))
    ax.set(xlim=(-2.4, 10), ylim=(-2.4, 8.2), aspect='equal')
    ax.axis('off')


def plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def picture(out, folders):
    from map_report import BLUE, INK, ORANGE
    plt = plots()
    fig, ax = plt.subplots(figsize=(10, 8.6), dpi=120)
    draw_map(ax)
    for folder, colour, wide in zip(folders, (BLUE, ORANGE), (5, 1.8)):
        rows, _ = read(folder)
        ax.plot(rows[:, 1], rows[:, 2], color=colour, lw=wide, alpha=0.6 if wide > 2 else 1, label=folder.name)
    ax.plot(0, 0, 'o', color=INK, ms=9)
    ax.annotate('start', (0, 0), (0.2, -0.5), color=INK, fontsize=12)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=2, frameon=False, fontsize=13)
    fig.savefig(out, bbox_inches='tight')


def frames(out, folder):
    """<out>/0001.jpg and so on, for 15 per second."""
    import cv2
    from map_report import BLUE, INK, ORANGE
    plt = plots()
    out.mkdir(parents=True, exist_ok=True)
    stamps = np.loadtxt(folder / 'associations.txt', usecols=0)
    rows, _ = read(folder)
    first, last = np.searchsorted(stamps, rows[[0, -1], 0])
    wanted = set(np.linspace(first, last, VIDEO_FRAMES).astype(int).tolist())
    fig, ax = plt.subplots(figsize=(7.2, 6), dpi=100)
    fig.subplots_adjust(0, 0, 1, 0.92)
    draw_map(ax)
    title = ax.set_title('', color=INK, fontsize=14)
    true, = ax.plot([], [], color=BLUE, lw=6, alpha=0.45, label='where it really is')
    own, = ax.plot([], [], color=ORANGE, lw=2, label='where it thinks it is')
    body, = ax.plot([], [], 'o', color=ORANGE, ms=13, mec='white', mew=2)
    look, = ax.plot([], [], color=ORANGE, lw=3)
    ax.legend(loc='center', bbox_to_anchor=(0.5, 0.36), frameon=False, fontsize=11)
    film, n = cv2.VideoCapture(str(folder / 'colour.mkv')), 0
    for i in range(last + 1):
        ok = film.grab()
        assert ok, f'the video ends at picture {i}'
        if i not in wanted:
            continue
        seen = cv2.resize(film.retrieve()[1], (800, 600), interpolation=cv2.INTER_AREA)
        k = i - first
        x, y, yaw = rows[k, 4:7]
        true.set_data(rows[:k + 1, 1], rows[:k + 1, 2])
        own.set_data(rows[:k + 1, 4], rows[:k + 1, 5])
        body.set_data([x], [y])
        look.set_data([x, x + 0.6 * np.cos(yaw)], [y, y + 0.6 * np.sin(yaw)])
        title.set_text(f'{rows[k, 0] - rows[0, 0]:.0f} s')
        fig.canvas.draw()
        plan = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
        n += 1
        cv2.imwrite(str(out / f'{n:04d}.jpg'), np.hstack([seen, plan]), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f'{n} pictures in {out}')


def selftest():
    from record_rgbd import optical_pose
    half, camera = np.sqrt(0.5), ([CAMERA_AHEAD, 0, 0.48], [0, 0, 0, 1])
    for turn, yaw in (([0, 0, 0, 1], 0), ([0, 0, half, half], np.pi / 2), ([0, 0, -half, half], -np.pi / 2)):
        place = base_places(np.array([[0, *np.concatenate(optical_pose(([1, 2, 0], turn), camera))]]))
        assert np.allclose(place, [[1, 2, yaw]]), place
    a, b = np.array([[0, 0.1], [1, 0.3]]), np.array([[-1, 0], [0.9, 0], [2, 0.0]])
    assert np.allclose(apart(a, b), [0.1, 0.3])
    assert abs(distance(np.array([[0, 0]]), np.array([[1, -1, 0], [1, 1, 0], [2, 1, 0], [2, -1, 0]])) - 1) < 1e-9
    print('selftest ok')


def main():
    what, *rest = sys.argv[1:] or ['']
    paths = [pathlib.Path(p) for p in rest]
    if what == '--selftest':
        selftest()
    elif what == 'numbers' and 1 <= len(paths) <= 2:
        numbers(paths)
    elif what == 'picture' and 2 <= len(paths) <= 3:
        picture(paths[0], paths[1:])
    elif what == 'frames' and len(paths) == 2:
        frames(*paths)
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
