#!/usr/bin/env python3
"""3D Gaussian mapping with given poses (gsplat): trains Gaussians on an RGB-D run.

    gs/run.sh python3 gs/train.py data/tum_sample --poses groundtruth.txt --iters 2000 --out data/tum_sample/gs
    gs/run.sh python3 gs/train.py --config <options>.yaml
    python3 gs/train.py --selftest

The poses are input, not estimated: this is not SLAM. With --pose-lr > 0 the map also nudges each
training pose to fit the pictures better (pose refinement); it still needs the input poses to start. Every --test-every-th frame is held out to score,
or the frames listed in --heldout. A held-out frame never trains the map, also not as a source of first Gaussians.
Writes point_cloud.ply (standard 3DGS layout), traj.txt (the poses used, TUM format),
stats.json and render_<stamp>.png (camera | render | depth) for one held-out frame.
"""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814  # degree-0 spherical harmonic


def quat_to_mat(q):
    """(qx, qy, qz, qw) -> 3x3 rotation."""
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_to_c2w(p):
    """[tx ty tz qx qy qz qw] -> 4x4 camera-to-world."""
    m = np.eye(4)
    m[:3, :3] = quat_to_mat(p[3:7])
    m[:3, 3] = p[:3]
    return m


def mat_to_quat(m):
    """3x3 rotation -> (qx, qy, qz, qw)."""
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1])
    return np.array([x, y, z, w])


def se3_exp(d):
    """Torch 6-vector (tx ty tz, rotation vector) -> 4x4 rigid transform, differentiable at zero."""
    import torch
    t, w = d[:3], d[3:]
    th = torch.sqrt((w * w).sum() + 1e-12)
    k = w / th
    z = torch.zeros_like(th)
    K = torch.stack([torch.stack([z, -k[2], k[1]]), torch.stack([k[2], z, -k[0]]), torch.stack([-k[1], k[0], z])])
    R = torch.eye(3, device=d.device) + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K
    return torch.cat([torch.cat([R, t[:, None]], 1), torch.tensor([[0, 0, 0, 1.0]], device=d.device)])


def backproject(depth_m, K, c2w, stride):
    """Depth image (metres) -> world points of every stride-th valid pixel, and their (v, u)."""
    v, u = np.mgrid[0:depth_m.shape[0]:stride, 0:depth_m.shape[1]:stride]
    z = depth_m[v, u]
    ok = z > 0
    v, u, z = v[ok], u[ok], z[ok]
    cam = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, np.ones_like(z)])
    return (c2w @ cam)[:3].T, v, u


def load_run(run, poses_name):
    """Frames of a recorded run that have a pose: list of (stamp, rgb path, depth path, c2w)."""
    import yaml
    cam = yaml.safe_load((run / 'camera.yaml').read_text())
    poses = {}
    for line in (run / poses_name).read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            f = line.split()
            poses[f[0]] = np.array(f[1:8], float)
    frames = []
    for line in (run / 'associations.txt').read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            t, rgb, _, depth = line.split()
            if t in poses:
                frames.append((t, run / rgb, run / depth, pose_to_c2w(poses[t]), poses[t]))
    return cam, frames


def split(n, n_main, test_every, heldout=None, stamps=()):
    """Held-out and training frame indices: every test_every-th frame of the main run is held out, or the
    ones whose stamp is in `heldout`. Extra runs (indices n_main..n-1) only train."""
    test = [i for i in range(n_main) if (i % test_every == 0 if heldout is None else stamps[i] in heldout)]
    if not 0 < len(test) < n_main:
        raise SystemExit(f'{len(test)} of {n_main} frames are held out: at least one must be, and not all')
    held = set(test)
    return test, [i for i in range(n) if i not in held]


def read_stamps(path):
    """The first word of every line that is not a comment."""
    return {line.split()[0] for line in Path(path).read_text().splitlines() if line.strip() and not line.startswith('#')}


def write_ply(path, means, scales_log, quats_wxyz, opacity_logit, sh0):
    """Standard 3DGS .ply: log scales, logit opacity, wxyz quaternions, SH DC colour."""
    from plyfile import PlyData, PlyElement
    names = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity',
             'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    n = len(means)
    cols = np.concatenate([means, np.zeros((n, 3)), sh0, opacity_logit[:, None], scales_log, quats_wxyz], 1)
    v = np.empty(n, dtype=[(k, 'f4') for k in names])
    for i, k in enumerate(names):
        v[k] = cols[:, i]
    PlyData([PlyElement.describe(v, 'vertex')]).write(str(path))


def train(a):
    import torch
    from PIL import Image
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy

    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cam, frames = load_run(run, a.poses)
    frames = frames[::a.every]
    if not frames:
        raise SystemExit(f'no frame of {run}/associations.txt has a pose in {a.poses}')
    n_main = len(frames)
    # More runs with exact poses and the same lens (ceiling cameras): appended after the car frames,
    # all used to train, never held out and never pose-refined.
    for extra in a.extra_runs:
        frames += load_run(Path(extra), a.poses)[1]
    test_i, train_i = split(len(frames), n_main, a.test_every, read_stamps(run / a.heldout) if a.heldout else None,
                            [f[0] for f in frames])
    test, trainf = [frames[i] for i in test_i], [frames[i] for i in train_i]
    W, H = int(cam['width']), int(cam['height'])
    K = np.array([[cam['fx'], 0, cam['cx']], [0, cam['fy'], cam['cy']], [0, 0, 1]])
    dev = 'cuda'

    def load(f):
        rgb = np.array(Image.open(f[1]).convert('RGB'))
        depth = np.asarray(Image.open(f[2]), np.uint16).copy()
        depth[depth > a.max_depth * cam['depth_scale']] = 0
        return rgb, depth

    t0 = time.time()
    data = [load(f) for f in frames]
    # Start from the depth pictures: one Gaussian per sampled pixel, coloured by that pixel.
    pts, cols = [], []
    for f, (rgb, depth) in ((frames[i], data[i]) for i in train_i):
        p, v, u = backproject(depth / cam['depth_scale'], K, f[3], a.init_stride)
        pts.append(p)
        cols.append(rgb[v, u] / 255)
    pts, cols = np.concatenate(pts), np.concatenate(cols)
    keep = np.random.default_rng(0).permutation(len(pts))[:a.init_points]
    pts, cols = pts[keep], cols[keep]
    n = len(pts)
    print(f'{len(trainf)} train frames, {len(test)} held out, {n} initial Gaussians')

    size = np.full((n, 3), np.log(a.init_size))
    params = torch.nn.ParameterDict({
        'means': torch.nn.Parameter(torch.tensor(pts, dtype=torch.float32, device=dev)),
        'scales': torch.nn.Parameter(torch.tensor(size, dtype=torch.float32, device=dev)),
        'quats': torch.nn.Parameter(torch.tensor([[1.0, 0, 0, 0]] * n, device=dev)),
        'opacities': torch.nn.Parameter(torch.logit(torch.full((n,), 0.5, device=dev))),
        'sh0': torch.nn.Parameter(torch.tensor((cols - 0.5) / SH_C0, dtype=torch.float32, device=dev)[:, None]),
    })
    extent = float(np.linalg.norm(pts - pts.mean(0), axis=1).max())
    lrs = {'means': 1.6e-4 * extent, 'scales': 5e-3, 'quats': 1e-3, 'opacities': 5e-2, 'sh0': 2.5e-3}
    opts = {k: torch.optim.Adam([{'params': params[k], 'lr': lr, 'name': k}], eps=1e-15) for k, lr in lrs.items()}
    strategy = DefaultStrategy(refine_start_iter=min(500, a.iters // 4), refine_stop_iter=int(a.iters * a.refine_stop),
                               reset_every=a.reset_every, verbose=False)
    strategy.check_sanity(params, opts)
    state = strategy.initialize_state(scene_scale=extent)

    # Position learning rate falls to 1 % by the end (as in 3DGS), so the map settles.
    scheds = [torch.optim.lr_scheduler.ExponentialLR(opts['means'], 0.01 ** (1 / a.iters))]

    Kt = torch.tensor(K, dtype=torch.float32, device=dev)[None]
    c2ws = torch.tensor(np.stack([f[3] for f in frames]), dtype=torch.float32, device=dev)
    # Pose refinement: one small correction per frame, applied in the camera frame.
    delta = torch.nn.Parameter(torch.zeros(len(frames), 6, device=dev))
    pose_opt = torch.optim.Adam([delta], lr=a.pose_lr) if a.pose_lr > 0 else None
    if pose_opt:
        scheds.append(torch.optim.lr_scheduler.ExponentialLR(pose_opt, 0.1 ** (1 / a.iters)))
    # A held-out frame never learns its own correction: it borrows the one of the nearest training frame of the run.
    mine = [i for i in train_i if i < n_main]
    src = list(range(len(frames)))
    for i in test_i:
        src[i] = min(mine, key=lambda j: abs(j - i))

    def c2w(i):
        return c2ws[i] @ se3_exp(delta[src[i]]) if pose_opt and i < n_main else c2ws[i]
    # Frames stay on the CPU as uint8/uint16 (a long run does not fit in 4 GB of VRAM, nor int32 depth in RAM).
    data = [(torch.from_numpy(r), torch.from_numpy(d)) for r, d in data]

    def frame(i):
        r, d = data[i]
        return r.to(dev).float() / 255, d.to(dev).float() / cam['depth_scale']
    index = {id(f): i for i, f in enumerate(frames)}

    def render(i):
        img, _, info = rasterization(params['means'], params['quats'], torch.exp(params['scales']),
                                     torch.sigmoid(params['opacities']), params['sh0'],
                                     torch.linalg.inv(c2w(i))[None], Kt, W, H,
                                     sh_degree=0, render_mode='RGB+ED', packed=False)
        return img[0, ..., :3].clamp(0, 1), img[0, ..., 3], info

    rng = np.random.default_rng(1)
    for step in range(a.iters):
        i = index[id(trainf[rng.integers(len(trainf))])]
        rgb, depth = frame(i)
        img, d, info = render(i)
        strategy.step_pre_backward(params, opts, state, step, info)
        valid = depth > 0
        loss = (img - rgb).abs().mean() + a.depth_weight * (d - depth)[valid].abs().mean()
        loss.backward()
        for o in list(opts.values()) + ([pose_opt] if pose_opt else []):
            o.step()
            o.zero_grad(set_to_none=True)
        for sc in scheds:
            sc.step()
        strategy.step_post_backward(params, opts, state, step, info, packed=False)
        if step % 500 == 0 or step == a.iters - 1:
            print(f'step {step:5d}  loss {loss.item():.4f}  gaussians {len(params["means"])}  {time.time() - t0:.0f} s', flush=True)
    train_s = time.time() - t0

    psnr, depth_err = [], []
    with torch.no_grad():
        for f in test:
            i = index[id(f)]
            img, d, _ = render(i)
            rgb, depth = frame(i)
            psnr.append(float(-10 * torch.log10(((img - rgb) ** 2).mean())))
            depth_err.append(float((d - depth)[depth > 0].abs().mean()))
        f = test[len(test) // 2]
        img, d, _ = render(index[id(f)])
        dvis = (d / a.max_depth).clamp(0, 1).cpu().numpy()
        strip = np.concatenate([data[index[id(f)]][0].numpy() / 255, img.cpu().numpy(), np.repeat(dvis[..., None], 3, 2)], 1)
        Image.fromarray((strip * 255).astype(np.uint8)).save(out / f'render_{f[0]}.png')

    write_ply(out / 'point_cloud.ply', params['means'].detach().cpu().numpy(),
              params['scales'].detach().cpu().numpy(),
              torch.nn.functional.normalize(params['quats'].detach(), dim=-1).cpu().numpy(),
              params['opacities'].detach().cpu().numpy(), params['sh0'].detach()[:, 0].cpu().numpy())
    with torch.no_grad():
        final = [c2w(i).cpu().numpy() for i in range(len(frames))]
    what = f'refined by the map from {a.poses}' if pose_opt else f'input from {a.poses}, not estimated'
    (out / 'traj.txt').write_text(
        f'# camera poses of the map ({what})\n# timestamp tx ty tz qx qy qz qw\n'
        + ''.join(f[0] + ' ' + ' '.join(f'{v:.6f}' for v in np.concatenate([m[:3, 3], mat_to_quat(m[:3, :3])]))
                  + '\n' for f, m in zip(frames, final)))
    shift = np.linalg.norm([m[:3, 3] - f[3][:3, 3] for f, m in zip(frames, final)], axis=1)
    stats = dict(method='3D Gaussian mapping with SLAM poses (gsplat)' + (', poses refined' if pose_opt else ''),
                 poses=a.poses, extra_runs=a.extra_runs, extra_frames=len(frames) - n_main, iters=a.iters, test_every=None if a.heldout else a.test_every, heldout=a.heldout, pose_lr=a.pose_lr,
                 pose_shift_cm_mean_max=[round(float(shift.mean()) * 100, 2), round(float(shift.max()) * 100, 2)],
                 train_frames=len(trainf), test_frames=len(test), gaussians=len(params['means']),
                 seconds=round(train_s, 1), test_psnr_db=round(float(np.mean(psnr)), 2),
                 test_depth_err_m=round(float(np.mean(depth_err)), 4),
                 peak_vram_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20),
                 peak_ram_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    (out / 'stats.json').write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


def selftest():
    import tempfile
    q = [0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]  # 90 degrees about z
    assert np.allclose(quat_to_mat(q) @ [1, 0, 0], [0, 1, 0])
    c2w = pose_to_c2w(np.array([1, 2, 3, 0, 0, 0, 1.0]))
    K = np.array([[100, 0, 2], [0, 100, 2], [0, 0, 1.0]])
    depth = np.zeros((4, 4))
    depth[2, 2] = 5  # the principal point, 5 m ahead
    p, _, _ = backproject(depth, K, c2w, 1)
    assert np.allclose(p, [[1, 2, 8]])
    with tempfile.TemporaryDirectory() as tmp:
        write_ply(Path(tmp) / 'a.ply', np.ones((2, 3)), np.zeros((2, 3)), np.tile([1.0, 0, 0, 0], (2, 1)),
                  np.zeros(2), np.zeros((2, 3)))
        from plyfile import PlyData
        v = PlyData.read(str(Path(tmp) / 'a.ply'))['vertex']
        assert len(v) == 2 and v['rot_0'][0] == 1 and len(v.properties) == 17
    import torch
    m = se3_exp(torch.tensor([1.0, 2, 3, 0, 0, np.pi / 2])).numpy()
    assert np.allclose(m[:3, :3], quat_to_mat(q), atol=1e-6) and np.allclose(m[:3, 3], [1, 2, 3])
    assert np.allclose(mat_to_quat(quat_to_mat([0.1, -0.2, 0.3, 0.9])), np.array([0.1, -0.2, 0.3, 0.9]) / np.linalg.norm([0.1, -0.2, 0.3, 0.9]))
    d = torch.zeros(6, requires_grad=True)
    se3_exp(d).sum().backward()
    assert torch.isfinite(d.grad).all()
    test, tr = split(25, 20, 10)
    assert test == [0, 10] and len(tr) == 23 and 20 in tr and 24 in tr and 10 not in tr
    test, tr = split(6, 5, 2, {'1.0', '3.0', '9.0'}, ['0.0', '1.0', '2.0', '3.0', '4.0', '1.0'])
    assert test == [1, 3] and tr == [0, 2, 4, 5]  # 5 is of an extra run: it trains, whatever its stamp
    print('selftest ok')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', help='yaml of option values (keys as below, with _), overridden by the command line')
    ap.add_argument('run', nargs='?', help='recorded run folder (TUM layout + camera.yaml)')
    ap.add_argument('--poses', default='slam_poses.txt', help='pose file inside the run folder')
    ap.add_argument('--out', help='output folder (default: <run>/gs)')
    ap.add_argument('--iters', type=int, default=7000)
    ap.add_argument('--every', type=int, default=1, help='use every n-th frame')
    ap.add_argument('--init-stride', type=int, default=8, help='pixel step when seeding from depth')
    ap.add_argument('--init-points', type=int, default=150000)
    ap.add_argument('--init-size', type=float, default=0.01, help='first Gaussian size in metres')
    ap.add_argument('--max-depth', type=float, default=5.0, help='ignore depth beyond this (m)')
    ap.add_argument('--depth-weight', type=float, default=0.1)
    ap.add_argument('--test-every', type=int, default=8, help='hold out every n-th frame to score')
    ap.add_argument('--heldout', help='file in the run folder with the stamps to hold out, instead of --test-every')
    ap.add_argument('--pose-lr', type=float, default=0.0, help='pose refinement step (0 = poses fixed)')
    ap.add_argument('--reset-every', type=int, default=10 ** 9, help='opacity reset period (steps)')
    ap.add_argument('--refine-stop', type=float, default=0.7, help='stop adding/removing Gaussians at this share of steps')
    ap.add_argument('--extra-runs', nargs='*', default=[], help='runs with exact poses and the same lens (ceiling), train only')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.config:
        import yaml
        ap.set_defaults(**yaml.safe_load(Path(a.config).read_text()))
        a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.run:
        ap.error('give a run folder')
    a.out = a.out or str(Path(a.run) / 'gs')
    train(a)


if __name__ == '__main__':
    main()
