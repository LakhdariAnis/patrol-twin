#!/usr/bin/env python3
"""Change detection with DINO + depth + colour: like gs/change_detect.py, with another test per pixel.

Simulation only. Needs the image and weights of gs/get_dino.sh. In this order:

    export GS_IMAGE=patrol_twin_gs
    gs/run.sh python3 gs/detect_dino.py --selftest
    gs/run.sh python3 gs/detect_dino.py --precision     # half against full precision, held-out pictures
    gs/run.sh python3 gs/detect_dino.py --calibrate     # held-out pictures -> config/detect_dino.json
    gs/run.sh python3 gs/detect_dino.py --run data/garage/patrol_change

DINO (DINOv2-Small, frozen) turns each 14 x 14 px patch of a picture into 384 numbers that describe what
is there. Each pixel gets three differences between the real and the expected picture:
  DINO    1 - cosine similarity of the patches, enlarged to pixels
  depth   metres, nearer or farther than the expected depths
  colour  Lab dE76
Each one is compared with the expected picture within +-8 px (DINO: +-1 patch), because the position is
a little wrong. Each is divided by its scale and cut at 1, and the score is their mean: 1 means that
all three are sure. A pixel changed when its score is above one threshold.
The scales of depth and colour are the limits of the old detector. The DINO scale and the threshold come
only from pictures of the mapping run that did not train the map (heldout.txt), where nothing changed.
Pose correction, blob cleaning, voting and output files are those of gs/change_detect.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import change_detect as cd  # noqa: E402

GARAGE = cd.REPO / 'data/garage'
WEIGHTS = cd.REPO / 'data/models/dinov2_small.safetensors'
CONFIG = cd.REPO / 'config/detect_dino.json'
PATCH = 14
DINO_QUANTILE = 0.99    # the DINO scale: 99 % of the held-out pixels are below it
MAX_BAD_PICTURES = 0.05  # the threshold: at most this share of held-out pictures may show a changed blob


class Dino:
    def __init__(self, half=False, dev='cuda'):
        import timm
        import torch
        self.dtype = torch.float16 if half else torch.float32
        self.net = timm.create_model('vit_small_patch14_dinov2.lvd142m', num_classes=0, dynamic_img_size=True,
                                     checkpoint_path=str(WEIGHTS)).eval().to(dev, self.dtype)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev)

    def __call__(self, *pictures):
        """HxWx3 pictures in 0..1 -> unit patch features [n, 384, rows, cols]."""
        import torch
        import torch.nn.functional as F
        x = torch.stack([(p - self.mean) / self.std for p in pictures]).permute(0, 3, 1, 2)
        rows, cols = round(x.shape[2] / PATCH), round(x.shape[3] / PATCH)
        x = F.interpolate(x, (rows * PATCH, cols * PATCH), mode='bicubic', antialias=True)
        with torch.no_grad():
            f = self.net.forward_features(x.to(self.dtype))[:, self.net.num_prefix_tokens:].float()
        return F.normalize(f, dim=-1).permute(0, 2, 1).reshape(len(x), -1, rows, cols)


def dino_difference(real, expected, shape):
    """Patch features [384, rows, cols] -> 1 - cosine to the most similar patch within +-1, per pixel."""
    import torch
    import torch.nn.functional as F
    _, h, w = real.shape
    pad = F.pad(expected[None], [1] * 4, mode='replicate')[0]
    best = torch.stack([(real * pad[:, y:y + h, x:x + w]).sum(0) for y in range(3) for x in range(3)]).amax(0)
    return F.interpolate((1 - best)[None, None], shape, mode='bilinear')[0, 0]


def differences(dino, rgb, depth, rgb_e, depth_e, slack=cd.SLACK_PX):
    """-> DINO, depth (m) and colour (dE) difference [3, H, W], appeared and valid (bool HxW)."""
    import torch
    import torch.nn.functional as F
    k = 2 * slack + 1
    near = -F.max_pool2d(-torch.where(depth_e > 0, depth_e, torch.inf)[None, None], k, 1, slack)[0, 0]
    far = F.max_pool2d(depth_e[None, None], k, 1, slack)[0, 0]
    holes = F.max_pool2d((depth_e <= 0).float()[None, None], k, 1, slack)[0, 0] > 0
    valid = (depth > 0) & (depth <= cd.MAX_DEPTH) & ~holes
    d_depth = torch.where(valid, torch.maximum(near - depth, depth - far).clamp(min=0), 0.0)
    lab, lab_e = cd.srgb_to_lab(rgb), F.pad(cd.srgb_to_lab(rgb_e).permute(2, 0, 1), [slack] * 4, mode='replicate')
    H, W = depth.shape
    d_colour = torch.stack([(lab - lab_e[:, y:y + H, x:x + W].permute(1, 2, 0)).norm(dim=-1)
                            for y in range(0, k, slack // 2) for x in range(0, k, slack // 2)]).amin(0)
    real, expected = dino(rgb, rgb_e)
    return (torch.stack([dino_difference(real, expected, (H, W)), d_depth, d_colour]),
            depth < near - cd.DEPTH_DIFF, valid)


def score_of(diff, scales):
    """[3, H, W] differences -> score 0..1."""
    return (diff / diff.new_tensor(scales)[:, None, None]).clamp(max=1).mean(0)


def changed(score, valid, threshold):
    return cd.big_blobs(cd.clean(valid & (score > threshold)))


def heldout_pairs(ply, align, box=None):
    """Held-out pictures of the mapping run, each with its expected picture at the corrected robot pose."""
    import torch
    import yaml
    from PIL import Image
    run = GARAGE / 'full2/car'
    stamps = {s for s in (GARAGE / 'heldout.txt').read_text().split('\n') if s and not s.startswith('#')}
    frames = [f for f in cd.frames_of(run) if f[0] in stamps]
    if len(frames) != len(stamps):
        raise SystemExit(f'{len(stamps)} held-out pictures in the list, {len(frames)} found')
    cam = yaml.safe_load((run / 'camera.yaml').read_text())
    T = np.linalg.inv(cd.read_align(align))
    rend = cd.Renderer(ply, cam)
    K = rend.K[0].cpu().numpy().astype(np.float64)
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=rend.dev)  # noqa: E731
    view = lambda c: rend(np.concatenate([(T @ c)[:3, 3], cd.mat_quat(T @ c)]))  # noqa: E731
    for stamp, rgb_p, depth_p, pose in frames:
        rgb = np.asarray(Image.open(rgb_p).convert('RGB'), np.float64) / 255
        depth = np.asarray(Image.open(depth_p), np.float64) / cam['depth_scale']
        c2w = cd.pose_to_c2w(pose)
        if box:
            rgb, depth = cd.paste_box(rgb, depth, K, c2w, *box)
        c2w = c2w @ cd.refine_pose(t(depth), t(view(c2w)[1]), K)
        yield stamp, t(rgb), t(depth), *map(t, view(c2w))


def calibrate(ply, align, half):
    """The DINO scale and the threshold from the held-out pictures -> CONFIG."""
    import torch
    dino = Dino(half)
    seen = [differences(dino, *p) for _, *p in heldout_pairs(ply, align)]
    values = torch.cat([d[0][v] for d, _, v in seen]).cpu().numpy()
    scales = [round(float(np.quantile(values, DINO_QUANTILE)), 3), cd.DEPTH_DIFF, cd.DELTA_E]
    scores = [(score_of(d, scales), v) for d, _, v in seen]
    allowed = int(MAX_BAD_PICTURES * len(seen))
    table = {}
    for step in range(5, 100):
        table[step / 100] = sum(bool(changed(s, v, step / 100).any()) for s, v in scores)
    threshold = min(t for t in table if all(n <= allowed for u, n in table.items() if u >= t))
    old = sum(bool(cd.changed_pixels(*p)[0].any()) for _, *p in heldout_pairs(ply, align))
    print(f'pictures with a changed blob, of {len(seen)} (old detector: {old}):')
    print('  ' + ', '.join(f'{t}: {n}' for t, n in table.items() if round(t * 100) % 5 == 0 or t == threshold))
    config = {'half_precision': half, 'scales': {'dino': scales[0], 'depth_m': scales[1], 'delta_e': scales[2]},
              'threshold': threshold, 'min_blob_px': cd.MIN_BLOB, 'min_frames': cd.MIN_FRAMES,
              'set_on': f'{len(seen)} held-out pictures of the mapping run (heldout.txt), nothing changed there',
              'rule': f'smallest threshold with a changed blob in at most {allowed} of them; '
                      f'DINO scale = {DINO_QUANTILE} quantile'}
    CONFIG.parent.mkdir(exist_ok=True)
    CONFIG.write_text(json.dumps(config, indent=1) + '\n')
    print(json.dumps(config, indent=1), f'\n-> {CONFIG}')


def precision(ply, align, n=8):
    """Half against full precision on n held-out pictures: difference, time, memory."""
    import torch
    pairs = [p for _, *p in heldout_pairs(ply, align)][::37 // n][:n]
    out = {}
    for name, half in (('full', False), ('half', True)):
        dino = Dino(half)
        dino(pairs[0][0], pairs[0][2])  # warm up
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        torch.cuda.synchronize()
        t0 = time.time()
        out[name] = [dino(p[0], p[2]) for p in pairs]
        torch.cuda.synchronize()
        print(f'{name}: {(time.time() - t0) / n * 1000:.0f} ms per picture pair, DINO weights '
              f'{sum(w.numel() * w.element_size() for w in dino.net.parameters()) / 2 ** 20:.0f} MB, peak '
              f'{(torch.cuda.max_memory_allocated() - before) / 2 ** 20:.0f} MB more while running, '
              f'broken numbers {sum(int((~f.isfinite()).sum()) for f in out[name])}')
        del dino
    shape = pairs[0][1].shape
    a, b = (torch.stack([dino_difference(*f, shape) for f in out[k]]) for k in ('full', 'half'))
    print(f'DINO difference, half minus full: mean {(a - b).abs().mean():.5f}, max {(a - b).abs().max():.5f} '
          f'(typical size {a.mean():.3f})')


def detect(ply, align, run, out):
    config = json.loads(CONFIG.read_text())
    dino = Dino(config['half_precision'])
    scales = list(config['scales'].values())

    def compare(rgb, depth, rgb_e, depth_e):
        diff, appeared, valid = differences(dino, rgb, depth, rgb_e, depth_e)
        return changed(score_of(diff, scales), valid, config['threshold']), appeared
    return cd.detect(ply, align, run, out, compare=compare, thresholds=config)


def selftest():
    """A made-up change: a brown box pasted into a held-out picture is found, and nothing else is."""
    import torch
    e = torch.zeros(4, 3, 3)
    e[0] = 1
    r = e.clone()
    r[:, 1, 1] = torch.tensor([0.0, 1, 0, 0])
    d = dino_difference(r, e, (3, 3))
    assert d[1, 1] == 1 and d.sum() == 1, d
    s = score_of(torch.tensor([9.0, 0.075, 0]).reshape(3, 1, 1), [0.5, 0.15, 25])  # 1, a half and 0
    assert abs(float(s) - 0.5) < 1e-6, s
    ply, align = GARAGE / 'full/gs/point_cloud.ply', GARAGE / 'align.yaml'
    dino = Dino()
    clean_ = next(heldout_pairs(ply, align))[1:]
    rgb, depth, rgb_e, depth_e = clean_
    # A flat brown square of 96 x 96 px, 1 m away (25 x 25 cm).
    H, W = depth.shape
    h = 48
    rgb, depth = rgb.clone(), depth.clone()
    box = (slice(H // 2 - h, H // 2 + h), slice(W // 2 - h, W // 2 + h))
    rgb[box], depth[box] = torch.tensor([0.62, 0.42, 0.22], device=rgb.device), 1.0
    config = json.loads(CONFIG.read_text()) if CONFIG.exists() else {'scales': {'d': 0.45, 'z': 0.15, 'c': 25}, 'threshold': 0.5}
    scales = list(config['scales'].values())
    diff, appeared, valid = differences(dino, rgb, depth, rgb_e, depth_e)
    m = changed(score_of(diff, scales), valid, config['threshold'])
    inside = torch.zeros_like(m)
    inside[box] = True
    grown = cd._pool(inside, 41)
    print(f'pasted box: {float((m & inside).sum() / inside.sum()):.0%} of it found, {int((m & ~grown).sum())} px elsewhere')
    assert (m & inside).sum() > 0.5 * inside.sum() and appeared[inside].all() and not (m & ~grown).any()
    diff, _, valid = differences(dino, *clean_)
    assert not changed(score_of(diff, scales), valid, config['threshold']).any()
    print('selftest ok')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default=GARAGE / 'full/gs/point_cloud.ply')
    ap.add_argument('--align', default=GARAGE / 'align.yaml')
    ap.add_argument('--run', help='patrol folder (TUM RGB-D with slam_poses.txt)')
    ap.add_argument('--out', help='output folder (default <run>/changes_dino)')
    ap.add_argument('--calibrate', action='store_true')
    ap.add_argument('--half', action='store_true', help='with --calibrate: use half precision from now on')
    ap.add_argument('--precision', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.precision:
        return precision(a.map, a.align)
    if a.calibrate:
        return calibrate(a.map, a.align, a.half)
    if not a.run:
        ap.error('give --run, --calibrate, --precision or --selftest')
    detect(a.map, a.align, a.run, a.out or Path(a.run) / 'changes_dino')


if __name__ == '__main__':
    main()
