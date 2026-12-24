#!/usr/bin/env python3
"""Scores a 3D map on the pictures that were set aside (heldout.txt): the map never trained on them.

    gs/run.sh python3 gs/score_map.py --run ws/data/map --map ws/data/map/gs [--show <stamp> ...]
    gs/run.sh python3 gs/score_map.py --selftest

Each picture is drawn at the robot's own idea of its place (slam_poses.txt), moved onto the map with the depth picture
(refine_pose, as the change detector does it), and drawn again there. Gazebo's true position is not used.
Writes score.json into the map folder, and one show_<stamp>.png per --show: real, map, depth error.

  PSNR         how alike the two colour pictures are, in dB; higher is better
  depth error  metres between the measured and the drawn depth, where both have one, up to --max-depth
  empty        share of the picture where the map draws nothing
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import load_run, pose_to_c2w, mat_to_quat, read_stamps  # noqa: E402

ROOM = Path(__file__).resolve().parent.parent / 'ws/src/ros2_car_description/worlds/pump_room.yaml'
NEAR = 0.15  # m from a wall, the floor or the ceiling still belongs to it


def parts_of(points, room):
    """{name: mask} of the world points (H x W x 3) at the sides of the room; `things` is the rest."""
    x, y, z = np.moveaxis(points, -1, 0)
    found = {'ceiling': z > room['height'] - NEAR, 'floor': z < NEAR}
    rest = ~found['ceiling'] & ~found['floor']
    for name, near in (('west wall', x < room['x_min'] + NEAR), ('east wall', x > room['x_max'] - NEAR),
                       ('south wall', y < room['y_min'] + NEAR), ('north wall', y > room['y_max'] - NEAR)):
        found[name] = rest & near
        rest = rest & ~near
    return {**found, 'things': rest}


def world_points(depth, K, c2w):
    v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)
    return cam @ c2w[:3, :3].T + c2w[:3, 3]


def psnr(a, b):
    return float(-10 * np.log10(((a - b) ** 2).mean()))


def score(a):
    import torch
    import yaml
    from PIL import Image
    from change_detect import refine_pose
    from render import Renderer
    run, out = Path(a.run), Path(a.map)
    room = yaml.safe_load(ROOM.read_text())['room']
    cam, frames = load_run(run, 'slam_poses.txt')
    held = read_stamps(run / 'heldout.txt')
    frames = [f for f in frames if f[0] in held][::a.every]
    if not frames or set(a.show) - {f[0] for f in frames}:
        raise SystemExit('no set-aside picture here, or --show names one that is not set aside')
    draw = Renderer(out / 'point_cloud.ply', cam)
    K = draw.K[0].cpu().numpy().astype(float)
    rows, sides, drawing = [], {}, []
    for stamp, rgb_file, depth_file, _, pose in frames:
        real = np.asarray(Image.open(rgb_file).convert('RGB'), np.float32) / 255
        depth = np.asarray(Image.open(depth_file), np.float32) / cam['depth_scale']
        depth[depth > a.max_depth] = 0
        first, first_depth = draw(pose)
        t0 = time.time()
        fix = refine_pose(torch.tensor(depth, device=draw.dev), torch.tensor(first_depth, device=draw.dev), K)
        c2w = pose_to_c2w(pose) @ fix
        rgb, drawn = draw(np.concatenate([c2w[:3, 3], mat_to_quat(c2w[:3, :3])]))
        drawing.append(time.time() - t0)
        both = (depth > 0) & (drawn > 0)
        error = np.where(both, np.abs(drawn - depth), 0)
        for name, there in parts_of(world_points(depth, K, c2w), room).items():
            there = there & both
            if there.sum() >= 1000:
                sides.setdefault(name, []).append((int(there.sum()), float(error[there].sum()),
                                                   float(((rgb - real) ** 2).mean(-1)[there].sum())))
        ahead = c2w[:3, 2]
        rows.append({'stamp': stamp, 'x': round(float(c2w[0, 3]), 2), 'y': round(float(c2w[1, 3]), 2),
                     'looks_deg': round(float(np.degrees(np.arctan2(ahead[1], ahead[0])))),
                     'psnr_db': round(psnr(rgb, real), 2), 'psnr_before_move_db': round(psnr(first, real), 2),
                     'depth_error_m': round(float(error[both].mean()), 4), 'empty': round(float((drawn == 0).mean()), 4),
                     'moved_cm': round(float(np.linalg.norm(fix[:3, 3])) * 100, 1)})
        if stamp in a.show:
            shade = np.repeat(np.clip(error / 0.2, 0, 1)[..., None], 3, 2)  # white: 20 cm or more
            Image.fromarray((np.concatenate([real, rgb, shade], 1) * 255 + 0.5).astype(np.uint8)).save(out / f'show_{stamp}.png')
    total = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in ('psnr_db', 'psnr_before_move_db', 'depth_error_m', 'empty', 'moved_cm')}
    parts = {}
    for name, found in sides.items():
        n, metres, square = np.sum(found, axis=0)
        parts[name] = {'depth_error_m': round(metres / n, 4), 'psnr_db': round(float(-10 * np.log10(square / n)), 2),
                       'share_of_pixels': round(n / sum(f[0] for v in sides.values() for f in v), 3)}
    result = {'pictures': len(rows), **total, 'worst_psnr_db': min(r['psnr_db'] for r in rows),
              's_per_picture': round(float(np.mean(drawing[1:] or drawing)), 3),  # the first one loads the program
              'peak_gpu_mb': round(torch.cuda.max_memory_allocated() / 2 ** 20), 'parts': parts, 'each': rows}
    (out / 'score.json').write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ('each', 'parts')}))
    for name, part in parts.items():
        print(f'  {name:<11}', part)
    for r in sorted(rows, key=lambda r: r['psnr_db'])[:8]:
        print('  worst', r)


def selftest():
    room = {'x_min': -2, 'x_max': 10, 'y_min': -2, 'y_max': 8, 'height': 4}
    points = np.array([[[0, 0, 4.0], [0, 0, 0.0], [-2.0, 0, 1], [10, 0, 1], [0, -2, 1], [0, 8, 1], [3, 3, 1.0]]])
    found = parts_of(points, room)
    assert [name for i in range(7) for name, there in found.items() if there[0, i]] \
        == ['ceiling', 'floor', 'west wall', 'east wall', 'south wall', 'north wall', 'things']
    K = np.array([[100, 0, 2], [0, 100, 2], [0, 0, 1.0]])
    depth = np.zeros((4, 4))
    depth[2, 2] = 5  # the principal point, 5 m ahead of a camera at (1, 2, 3) that looks along z
    assert np.allclose(world_points(depth, K, pose_to_c2w(np.array([1, 2, 3, 0, 0, 0, 1.0])))[2, 2], [1, 2, 8])
    assert abs(psnr(np.zeros((2, 2)), np.full((2, 2), 0.1)) - 20) < 1e-6
    print('selftest ok')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', help='recording with slam_poses.txt and heldout.txt')
    ap.add_argument('--map', help='folder with point_cloud.ply; score.json goes there')
    ap.add_argument('--every', type=int, default=1, help='score every n-th set-aside picture')
    ap.add_argument('--max-depth', type=float, default=10.0, help='as in training (m)')
    ap.add_argument('--show', nargs='*', default=[], metavar='STAMP')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not (a.run and a.map):
        ap.error('give --run and --map')
    score(a)


if __name__ == '__main__':
    main()
