#!/usr/bin/env python3
"""Shared renderer: draws RGB and depth from a Gaussian map (.ply) for a list of camera poses.

    gs/run.sh python3 gs/render.py --ply data/garage/full/gs/point_cloud.ply \
        --poses poses.txt --camera data/garage/full/camera.yaml --out DIR [--width 1280 --height 720] [--zmax 2.0]
    gs/run.sh python3 gs/render.py --selftest

Poses are TUM lines (t x y z qx qy qz qw, camera optical frame in the map's frame).
Writes DIR/rgb/<t>.png and DIR/depth/<t>.png (16-bit, scaled by depth_scale, like the recorded runs).
--width/--height keep the focal length per pixel and centre the image, so 1280x720 from a 640x480
camera is the same view, twice as sharp and cropped top and bottom.
--zmax draws only the Gaussians whose centre is below that height (map z).
"""
import argparse
from pathlib import Path

import numpy as np

from train import SH_C0, pose_to_c2w


def read_poses(path):
    """TUM file -> list of (stamp string, [tx ty tz qx qy qz qw])."""
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            f = line.split()
            out.append((f[0], np.array(f[1:8], float)))
    return out


def intrinsics(cam, width=None, height=None):
    """3x3 K for the output size: focal scaled by the width ratio, optical centre moved with the crop."""
    w0, h0 = int(cam['width']), int(cam['height'])
    W, H = width or w0, height or h0
    s = W / w0
    return np.array([[cam['fx'] * s, 0, cam['cx'] * s],
                     [0, cam['fy'] * s, cam['cy'] * s + (H - h0 * s) / 2],
                     [0, 0, 1]]), W, H


def load_ply(path, dev):
    """Standard 3DGS .ply -> activated tensors (means, quats wxyz, scales, opacities, sh0 [N,1,3])."""
    import torch
    from plyfile import PlyData
    v = PlyData.read(str(path))['vertex']

    def cols(*names):
        return torch.tensor(np.stack([np.asarray(v[n], np.float32) for n in names], 1), device=dev)
    return (cols('x', 'y', 'z'), cols('rot_0', 'rot_1', 'rot_2', 'rot_3'),
            torch.exp(cols('scale_0', 'scale_1', 'scale_2')), torch.sigmoid(cols('opacity')[:, 0]),
            cols('f_dc_0', 'f_dc_1', 'f_dc_2')[:, None])


class Renderer:
    def __init__(self, ply, cam, width=None, height=None, zmax=None, dev='cuda'):
        import torch
        self.torch, self.dev = torch, dev
        self.g = load_ply(ply, dev)
        if zmax is not None:
            keep = self.g[0][:, 2] < zmax
            self.g = tuple(t[keep] for t in self.g)
        K, self.W, self.H = intrinsics(cam, width, height)
        self.K = torch.tensor(K, dtype=torch.float32, device=dev)[None]

    def __call__(self, pose):
        """7-vector pose -> (rgb HxWx3 in 0..1, depth HxW in metres, 0 where nothing is drawn)."""
        from gsplat import rasterization
        torch = self.torch
        view = torch.tensor(np.linalg.inv(pose_to_c2w(pose)), dtype=torch.float32, device=self.dev)[None]
        means, quats, scales, opac, sh0 = self.g
        with torch.no_grad():
            img, alpha, _ = rasterization(means, quats, scales, opac, sh0, view, self.K, self.W, self.H,
                                          sh_degree=0, render_mode='RGB+ED', packed=False)
        rgb = img[0, ..., :3].clamp(0, 1).cpu().numpy()
        depth = img[0, ..., 3].cpu().numpy()
        depth[alpha[0, ..., 0].cpu().numpy() < 0.5] = 0  # mostly empty pixel: no depth
        return rgb, depth


def write(out, stamp, rgb, depth, depth_scale):
    from PIL import Image
    Image.fromarray((rgb * 255 + 0.5).astype(np.uint8)).save(out / 'rgb' / f'{stamp}.png')
    Image.fromarray(np.clip(depth * depth_scale, 0, 65535).astype(np.uint16)).save(out / 'depth' / f'{stamp}.png')


def selftest():
    import tempfile
    import yaml
    from train import write_ply
    cam = dict(fx=100.0, fy=100.0, cx=32.0, cy=24.0, width=64, height=48, depth_scale=1000.0)
    K, W, H = intrinsics(cam, 128, 72)
    assert (W, H) == (128, 72) and np.allclose(K[0], [200, 0, 64]) and np.allclose(K[1], [0, 200, 36])
    # Two red blobs in front of a camera at the origin looking along map +z, 2 m and 3 m away.
    # Map z is depth here, so zmax=2.5 keeps only the near one.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        means = np.array([[0, 0, 2.0], [0.2, 0, 3.0]])
        write_ply(tmp / 'a.ply', means, np.log(np.full((2, 3), 0.3)), np.tile([1.0, 0, 0, 0], (2, 1)),
                  np.full(2, 6.0), np.tile((np.array([1.0, 0, 0]) - 0.5) / SH_C0, (2, 1)))
        (tmp / 'cam.yaml').write_text(yaml.safe_dump(cam))
        (tmp / 'p.txt').write_text('# t x y z qx qy qz qw\n1.0 0 0 0 0 0 0 1\n')
        r = Renderer(tmp / 'a.ply', cam)
        rgb, depth = r(read_poses(tmp / 'p.txt')[0][1])
        c = rgb[24, 32]
        assert c[0] > 0.9 and c[1] < 0.1 and c[2] < 0.1, c
        assert abs(depth[24, 32] - 2.0) < 0.05, depth[24, 32]
        assert depth[0, 0] == 0
        r = Renderer(tmp / 'a.ply', cam, zmax=2.5)
        assert len(r.g[0]) == 1
        main(['--ply', str(tmp / 'a.ply'), '--poses', str(tmp / 'p.txt'), '--camera', str(tmp / 'cam.yaml'),
              '--out', str(tmp / 'out'), '--width', '128', '--height', '72'])
        from PIL import Image
        d = np.asarray(Image.open(tmp / 'out' / 'depth' / '1.0.png'))
        assert d.shape == (72, 128) and d.dtype == np.uint16 and abs(int(d[36, 64]) - 2000) < 50
    print('selftest ok')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ply')
    ap.add_argument('--poses', help='TUM pose file')
    ap.add_argument('--camera', help='camera.yaml (fx fy cx cy width height depth_scale)')
    ap.add_argument('--out')
    ap.add_argument('--width', type=int)
    ap.add_argument('--height', type=int)
    ap.add_argument('--zmax', type=float, help='draw only Gaussians below this height (m)')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not (a.ply and a.poses and a.camera and a.out):
        ap.error('give --ply, --poses, --camera and --out')
    import yaml
    cam = yaml.safe_load(Path(a.camera).read_text())
    out = Path(a.out)
    (out / 'rgb').mkdir(parents=True, exist_ok=True)
    (out / 'depth').mkdir(parents=True, exist_ok=True)
    r = Renderer(a.ply, cam, a.width, a.height, a.zmax)
    poses = read_poses(a.poses)
    for stamp, pose in poses:
        write(out, stamp, *r(pose), cam['depth_scale'])
    print(f'{len(poses)} views of {len(r.g[0])} Gaussians -> {out}')


if __name__ == '__main__':
    main()
