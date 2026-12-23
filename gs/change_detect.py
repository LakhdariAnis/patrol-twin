#!/usr/bin/env python3
"""Change detection: compare a patrol with what the 3D map says the car should see.

Simulation only (Gazebo + ROS 2 recording, Gaussian map from gs/train.py).

    gs/run.sh python3 gs/change_detect.py --map data/garage/full/gs/point_cloud.ply \
        --align data/garage/align.yaml --run data/garage/<patrol> [--out DIR]
    gs/run.sh python3 gs/change_detect.py ... --synth-box 1.0,-2.0,0.4,0.4,0.3   # test: paste a box
    gs/run.sh python3 gs/change_detect.py --selftest

For each frame: the AMCL pose (slam_poses.txt, `map` frame) is moved into the 3D map frame with
align.yaml, and gs/render.py draws the expected RGB and depth. A pixel changed when the real depth is
valid and differs by more than 0.15 m; the colour (Lab dE76 above 25) is a second vote that can add
pixels but never removes a depth vote.
Before comparing, each frame is re-localised against the map (projective point-to-plane ICP of the real
depth onto the rendered depth, changed points left out as outliers) and rendered again at that pose.
Both votes are then checked against every expected pixel within +-8 px, so the pose error left over at
an edge is not a change.
The mask is cleaned (open, close) and only blobs over 400 px stay. Changed pixels are back-projected
into `map` (real depth for "appeared", expected depth for "gone") and voted into the 0.05 m grid of
maps/garage.yaml, one vote per frame per cell. Cells with at least 5 frames, joined with their
neighbours, are the changes.

Writes to <run>/changes/: changes.json, overlay/<stamp>.png (confirmed changes in red on the camera
image), topdown.png (changes on garage.pgm) and video/ frames, turned into overlay.mp4 (20 s) by ffmpeg
when it is installed (the GS image has none: the printed command runs on the host).

--synth-box cx,cy,sx,sy,h pastes a box (map frame, standing on the floor) into the depth and colour of
every frame that sees it, ray-cast with the same pose the detector uses. Truth is never read.

shortcut: runs after the patrol, not live; upgrade to a ROS node calling the renderer per frame if a live demo is needed
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render import Renderer, read_poses  # noqa: E402
from train import pose_to_c2w  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
GRID_YAML = REPO / 'maps/garage.yaml'
DEPTH_DIFF = 0.15   # m (3d-decisions, 307)
DELTA_E = 25.0      # Lab dE76 (3d-decisions, 307)
MIN_FRAMES = 5      # frames per cell (3d-decisions, 307)
MIN_BLOB = 400      # px per blob
MAX_DEPTH = 6.0     # m, the depth range the map was trained on (gs/config/*.yaml max_depth)
SLACK_PX = 8        # px, AMCL pose error (4.5 cm ATE, ~1 deg yaw = 6.7 px at fx 381), set before testing
FLOOR_Z = -0.059    # m, floor in `map` (AMCL base_link is 0.059 m below Gazebo's, step 302)
SHOW_FPS_S = 20.0   # video length (s)
VIDEO_FRAMES = 200


# ---------- files ----------

def read_align(path):
    """align.yaml (step 305): p_map = R p_3d + t -> 4x4 T_map_3d."""
    v = {}
    for line in Path(path).read_text().splitlines():
        if ':' in line and not line.startswith('#'):
            k, s = line.split(':', 1)
            v[k.strip()] = json.loads(s)
    T = np.eye(4)
    T[:3, :3] = np.array(v['rotation']).reshape(3, 3)
    T[:3, 3] = v['translation']
    return T


def read_grid(path=GRID_YAML):
    """Nav2 map yaml + pgm -> (image uint8 HxW, resolution, origin x, origin y)."""
    from PIL import Image
    meta = {}
    for line in Path(path).read_text().splitlines():
        if ':' in line:
            k, s = line.split(':', 1)
            meta[k.strip()] = s.strip()
    img = np.asarray(Image.open(Path(path).parent / meta['image']).convert('L'))
    ox, oy = json.loads(meta['origin'])[:2]
    return img, float(meta['resolution']), ox, oy


def frames_of(run):
    """(stamp, rgb path, depth path, 7-vector pose in map) for each associated frame with a SLAM pose."""
    poses = dict(read_poses(run / 'slam_poses.txt'))
    out = []
    for line in (run / 'associations.txt').read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            t, rgb, _, depth = line.split()
            if t in poses:
                out.append((t, run / rgb, run / depth, poses[t]))
    return out


# ---------- per-frame maths (torch, so it runs on the card) ----------

def srgb_to_lab(rgb):
    """[..., 3] sRGB in 0..1 -> CIE Lab (D65)."""
    import torch
    c = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = torch.tensor([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]],
                     dtype=rgb.dtype, device=rgb.device)
    xyz = (c @ M.T) / torch.tensor([0.95047, 1.0, 1.08883], dtype=rgb.dtype, device=rgb.device)
    f = torch.where(xyz > 0.008856, xyz.clamp(min=1e-9) ** (1 / 3), 7.787 * xyz + 16 / 116)
    return torch.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _pool(m, k, erode=False):
    import torch.nn.functional as F
    x = m.float()[None, None]
    x = -F.max_pool2d(-x, k, 1, k // 2) if erode else F.max_pool2d(x, k, 1, k // 2)
    return x[0, 0] > 0.5


def clean(mask, k=5):
    """Open (drop specks) then close (fill pin holes)."""
    m = _pool(_pool(mask, k, erode=True), k)
    return _pool(_pool(m, k), k, erode=True)


def components(mask):
    """8-connected labels (0 = background) by max-label propagation."""
    import torch
    import torch.nn.functional as F
    lab = torch.where(mask, torch.arange(1, mask.numel() + 1, device=mask.device,
                                         dtype=torch.float64).reshape(mask.shape), 0.0)
    while True:
        new = lab
        for _ in range(32):
            new = torch.where(mask, F.max_pool2d(new[None, None], 3, 1, 1)[0, 0], 0.0)
        if torch.equal(new, lab):
            return lab.long()
        lab = new


def big_blobs(mask, min_px=MIN_BLOB):
    import torch
    if not mask.any():
        return mask
    lab = components(mask)
    ids, counts = torch.unique(lab[mask], return_counts=True)
    keep = ids[counts > min_px]
    return mask & torch.isin(lab, keep)


def changed_pixels(rgb, depth, rgb_e, depth_e, max_depth=MAX_DEPTH, slack=SLACK_PX, colour='add'):
    """Real and expected (rgb HxWx3 0..1, depth HxW m, 0 = none) -> (mask, appeared) bool HxW.

    A pixel is compared with every expected pixel within +-slack px (pose error moves edges a few px):
    it is closer than all of them (appeared) or farther than all of them (gone) by DEPTH_DIFF, or, as
    the second vote, no colour nearby is within DELTA_E."""
    import torch
    import torch.nn.functional as F
    k = 2 * slack + 1
    near = torch.where(depth_e > 0, depth_e, torch.inf)
    near = -F.max_pool2d(-near[None, None], k, 1, slack)[0, 0]  # nearest expected depth in the window
    far = F.max_pool2d(depth_e[None, None], k, 1, slack)[0, 0]
    valid = (depth > 0) & (depth <= max_depth) & (F.max_pool2d((depth_e <= 0).float()[None, None], k, 1, slack)[0, 0] == 0)
    appeared = depth < near - DEPTH_DIFF
    gone = depth > far + DEPTH_DIFF
    lab, lab_e = srgb_to_lab(rgb), F.pad(srgb_to_lab(rgb_e).permute(2, 0, 1), [slack] * 4, mode='replicate')
    H, W = depth.shape
    de = torch.full_like(depth, torch.inf)
    for dy in range(0, k, slack // 2 or 1):
        for dx in range(0, k, slack // 2 or 1):
            de = torch.minimum(de, (lab - lab_e[:, dy:dy + H, dx:dx + W].permute(1, 2, 0)).norm(dim=-1))
    vote = appeared | gone
    # colour 'add': the colour vote adds pixels whose depth did not move (a flat thing like a poster);
    # 'veto': both votes must agree (misses a brown box on the brown wood floor, dE about 8);
    # 'off': depth vote only.
    if colour == 'add':
        vote = vote | (de > DELTA_E)
    elif colour == 'veto':
        vote = vote & (de > DELTA_E)
    mask = big_blobs(clean(valid & vote))
    return mask, appeared


def backproject(v, u, z, K, c2w):
    """Pixels (v, u) with z-depth (m) -> Nx3 points in the pose's world."""
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    return np.stack([x, y, z], 1) @ c2w[:3, :3].T + c2w[:3, 3]


def refine_pose(depth, depth_e, K, iters=10, stride=4, reject=0.10, max_move=(0.30, np.radians(5))):
    """Re-localise one frame against the map: projective point-to-plane ICP of the real depth onto the
    depth rendered at the AMCL pose. Points more than `reject` m off the surface (changes) are left out.
    Returns 4x4 T (real camera -> render camera) or the identity if the fit fails or moves too far."""
    import torch
    dev = depth.device
    H, W = depth_e.shape
    fx, fy, cx, cy = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
    v, u = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing='ij')
    pe = torch.stack([(u - cx) / fx * depth_e, (v - cy) / fy * depth_e, depth_e], -1).double()
    n = torch.cross(pe[1:-1, 2:] - pe[1:-1, :-2], pe[2:, 1:-1] - pe[:-2, 1:-1], dim=-1)
    n = torch.nn.functional.pad((n / n.norm(dim=-1, keepdim=True).clamp(min=1e-9)).permute(2, 0, 1), [1] * 4).permute(1, 2, 0)
    ve = (depth_e > 0) & torch.nn.functional.pad((depth_e[1:-1, 2:] > 0) & (depth_e[1:-1, :-2] > 0)
                                                 & (depth_e[2:, 1:-1] > 0) & (depth_e[:-2, 1:-1] > 0), [1] * 4)
    d = depth[::stride, ::stride]
    keep = (d > 0) & (d <= MAX_DEPTH)
    uu, vv, d = u[::stride, ::stride][keep], v[::stride, ::stride][keep], d[keep]
    pr = torch.stack([(uu - cx) / fx * d, (vv - cy) / fy * d, d], -1).double()
    T = torch.eye(4, dtype=torch.float64, device=dev)
    for _ in range(iters):
        q = pr @ T[:3, :3].T + T[:3, 3]
        pu = torch.round(q[:, 0] / q[:, 2] * fx + cx).long()
        pv = torch.round(q[:, 1] / q[:, 2] * fy + cy).long()
        ok = (q[:, 2] > 0) & (pu >= 0) & (pu < W) & (pv >= 0) & (pv < H)
        pu, pv, q = pu[ok], pv[ok], q[ok]
        good = ve[pv, pu]
        tgt, nn = pe[pv, pu][good], n[pv, pu][good]
        q = q[good]
        r = ((q - tgt) * nn).sum(-1)
        inl = r.abs() < reject
        if inl.sum() < 500:
            return np.eye(4)
        q, nn, r = q[inl], nn[inl], r[inl]
        J = torch.cat([torch.cross(q, nn, dim=-1), nn], -1)
        x = torch.linalg.solve(J.T @ J + 1e-6 * torch.eye(6, dtype=torch.float64, device=dev), -J.T @ r)
        w, t = x[:3], x[3:]
        th = w.norm()
        Kw = torch.tensor([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], dtype=torch.float64, device=dev)
        Rd = torch.eye(3, dtype=torch.float64, device=dev) + Kw if th < 1e-9 else torch.linalg.matrix_exp(Kw)
        D = torch.eye(4, dtype=torch.float64, device=dev)
        D[:3, :3], D[:3, 3] = Rd, t
        T = D @ T
    T = T.cpu().numpy()
    ang = np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))
    return T if np.linalg.norm(T[:3, 3]) <= max_move[0] and ang <= max_move[1] else np.eye(4)


# ---------- synthetic box ----------

def box_depth(K, W, H, c2w, lo, hi):
    """Z-depth (m, inf where missed) and face index (0..2 for x, y, z faces) of an axis-aligned box."""
    v, u = np.mgrid[0:H, 0:W]
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((H, W))], -1) @ c2w[:3, :3].T
    o = c2w[:3, 3]
    with np.errstate(divide='ignore', invalid='ignore'):
        t1, t2 = (lo - o) / d, (hi - o) / d
    tmin, tmax = np.minimum(t1, t2), np.maximum(t1, t2)
    tnear, face = np.nanmax(tmin, -1), np.nanargmax(tmin, -1)
    hit = (tnear <= np.nanmin(tmax, -1)) & (tnear > 0)
    return np.where(hit, tnear, np.inf), face  # camera rays have z = 1, so t is the z-depth


def paste_box(rgb, depth, K, c2w, lo, hi):
    """Draw a cardboard-brown box into a real frame (numpy, depth in m) where it is closer."""
    z, face = box_depth(K, rgb.shape[1], rgb.shape[0], c2w, lo, hi)
    m = (z < np.where(depth > 0, depth, np.inf))
    shade = np.array([0.8, 0.65, 1.0])[face]  # each face its own brightness
    rgb, depth = rgb.copy(), depth.copy()
    rgb[m] = np.array([0.62, 0.42, 0.22]) * shade[m, None]
    depth[m] = z[m]
    return rgb, depth


# ---------- gathering ----------

def vote(cells_per_frame, shape):
    """List of (flat cell ids of one frame) -> votes HxW (frames per cell)."""
    count = np.zeros(int(np.prod(shape)), int)
    for c in cells_per_frame:
        count[np.unique(c)] += 1
    return count.reshape(shape)


def clusters(count, min_frames=MIN_FRAMES):
    """Votes -> list of cell-index arrays, one per 8-connected group of cells seen in >= min_frames."""
    import torch
    keep = torch.tensor(count >= min_frames)
    if not keep.any():
        return []
    lab = components(keep).numpy()
    return [np.flatnonzero(lab.ravel() == i) for i in np.unique(lab[lab > 0])]


def describe(cells, kind, shape, res, ox, oy, pts, frames_hit, per_frame):
    """One change: centre and size from its points (map frame), frames that saw it."""
    h, _ = shape
    sel = np.isin(pts['cell'], cells) & (pts['kind'] == kind)
    p = pts['xyz'][sel]
    rows, cols = np.unravel_index(cells, shape)
    x = ox + (cols + 0.5) * res
    y = oy + (h - 1 - rows + 0.5) * res
    lo = [x.min() - res / 2, y.min() - res / 2, float(p[:, 2].min()) if len(p) else 0.0]
    hi = [x.max() + res / 2, y.max() + res / 2, float(p[:, 2].max()) if len(p) else 0.0]
    return {'type': 'appeared' if kind == 1 else 'gone',
            'centre_m': [round((a + b) / 2, 3) for a, b in zip(lo, hi)],
            'size_m': [round(b - a, 3) for a, b in zip(lo, hi)],
            'cells': int(len(cells)), 'frames': int(sum(np.isin(c, cells).any() for c in per_frame)),
            'max_frames_per_cell': int(frames_hit.ravel()[cells].max())}


# ---------- run ----------

def detect(ply, align, run, out, synth_box=None, every=1, refine=True, colour='add', compare=None, thresholds=None):
    """compare(rgb, depth, rgb_e, depth_e) -> (mask, appeared) replaces changed_pixels; thresholds describes it."""
    import torch
    import yaml
    from PIL import Image
    run, out = Path(run), Path(out)
    cam = yaml.safe_load((run / 'camera.yaml').read_text())
    T_3d_map = np.linalg.inv(read_align(align))
    rend = Renderer(ply, cam)
    K = rend.K[0].cpu().numpy().astype(np.float64)
    grid, res, ox, oy = read_grid()
    shape = grid.shape
    frames = frames_of(run)[::every]
    if synth_box:
        cx, cy, sx, sy, hz = synth_box
        box = (np.array([cx - sx / 2, cy - sy / 2, FLOOR_Z]), np.array([cx + sx / 2, cy + sy / 2, FLOOR_Z + hz]))

    cells = {1: [], 0: []}
    pts = {'xyz': [], 'cell': [], 'kind': []}
    moves = []
    masks = []  # packed per frame: changed pixels and their cell ids (for the overlays)
    t0 = time.time()
    for i, (stamp, rgb_p, depth_p, pose) in enumerate(frames):
        c2w = pose_to_c2w(pose)
        rgb = np.asarray(Image.open(rgb_p).convert('RGB'), np.float64) / 255
        depth = np.asarray(Image.open(depth_p), np.float64) / cam['depth_scale']
        if synth_box:
            rgb, depth = paste_box(rgb, depth, K, c2w, *box)
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=rend.dev)  # noqa: E731
        view = lambda c: rend(np.concatenate([(T_3d_map @ c)[:3, 3], mat_quat(T_3d_map @ c)]))  # noqa: E731
        rgb_e, depth_e = view(c2w)
        if refine:
            fix = refine_pose(t(depth), t(depth_e), K)
            moves.append(float(np.linalg.norm(fix[:3, 3])))
            if not np.allclose(fix, np.eye(4)):
                c2w = c2w @ fix
                rgb_e, depth_e = view(c2w)
        real_and_expected = t(rgb), t(depth), t(rgb_e), t(depth_e)
        mask, appeared = compare(*real_and_expected) if compare else changed_pixels(*real_and_expected, colour=colour)
        mask, appeared = mask.cpu().numpy(), appeared.cpu().numpy()
        v, u = np.nonzero(mask)
        kind = appeared[v, u].astype(int)
        z = np.where(kind == 1, depth[v, u], depth_e[v, u])
        p = backproject(v, u, z, K, c2w)
        col = np.floor((p[:, 0] - ox) / res).astype(int)
        row = shape[0] - 1 - np.floor((p[:, 1] - oy) / res).astype(int)
        inside = (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
        cid = np.where(inside, row * shape[1] + np.clip(col, 0, shape[1] - 1), -1)
        for k in (1, 0):
            cells[k].append(cid[inside & (kind == k)])
        s = slice(None, None, 4)
        pts['xyz'].append(p[s]), pts['cell'].append(cid[s]), pts['kind'].append(kind[s])
        masks.append((v.astype(np.int16), u.astype(np.int16), cid, kind))
        if i % 100 == 0:
            print(f'{i}/{len(frames)} {stamp}: {len(v)} changed px', flush=True)
    cost = {'s_per_picture': round((time.time() - t0) / len(frames), 3),
            'peak_gpu_mb': round(torch.cuda.max_memory_allocated() / 2 ** 20),
            'peak_gpu_reserved_mb': round(torch.cuda.max_memory_reserved() / 2 ** 20)}
    pts = {k: np.concatenate(v) if v else np.zeros(0) for k, v in pts.items()}
    if len(pts['xyz']) == 0:
        pts['xyz'] = np.zeros((0, 3))

    changes, keep_cells = [], {1: np.zeros(0, int), 0: np.zeros(0, int)}
    for k in (1, 0):
        count = vote(cells[k], shape)
        for c in clusters(count):
            changes.append(describe(c, k, shape, res, ox, oy, pts, count, cells[k]))
            keep_cells[k] = np.concatenate([keep_cells[k], c])

    out.mkdir(parents=True, exist_ok=True)
    for d in ('overlay', 'video'):
        shutil.rmtree(out / d, ignore_errors=True)
        (out / d).mkdir()
    hit_frames = []
    for i, (v, u, cid, kind) in enumerate(masks):
        red = np.zeros(len(v), bool)
        for k in (1, 0):
            red |= (kind == k) & np.isin(cid, keep_cells[k])
        if red.any():
            hit_frames.append(i)
            overlay(frames[i], v[red], u[red], cam, K, synth_box and box).save(out / 'overlay' / f'{frames[i][0]}.png')
    pick = sorted(set(np.linspace(0, len(frames) - 1, VIDEO_FRAMES).astype(int).tolist()) | set(hit_frames))
    for n, i in enumerate(pick):
        if i in hit_frames:
            img = Image.open(out / 'overlay' / f'{frames[i][0]}.png')
        else:
            img = overlay(frames[i], [], [], cam, K, synth_box and box)
        img.save(out / 'video' / f'{n:05d}.jpg', quality=90)
    fps = len(pick) / SHOW_FPS_S
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-framerate', f'{fps:.3f}', '-i', str(out / 'video/%05d.jpg'),
           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-vf', 'scale=960:-2', str(out / 'overlay.mp4')]
    if shutil.which('ffmpeg'):
        subprocess.run(cmd, check=True)
    else:
        print('no ffmpeg here; on the host run:\n  ' + ' '.join(cmd))
    topdown(grid, res, ox, oy, frames, changes, synth_box).save(out / 'topdown.png')
    summary = {'simulation': 'Gazebo + ROS 2 recording, 3D map from gs/train.py',
               'run': str(run), 'map': str(ply), 'frames': len(frames),
               'thresholds': thresholds or {'depth_m': DEPTH_DIFF, 'delta_e': DELTA_E, 'min_frames': MIN_FRAMES,
                              'min_blob_px': MIN_BLOB, 'colour_vote': colour, 'max_depth_m': MAX_DEPTH, 'grid_m': res},
               'synth_box': synth_box and {'centre_m': [synth_box[0], synth_box[1], FLOOR_Z + synth_box[4] / 2],
                                           'size_m': [synth_box[2], synth_box[3], synth_box[4]]},
               'pose_refine': refine and {'frames_moved': int(sum(m > 0 for m in moves)),
                                          'move_m_median': round(float(np.median(moves)), 4),
                                          'move_m_max': round(float(np.max(moves)), 4)},
               'frames_with_changed_px': int(sum(len(m[0]) > 0 for m in masks)),
               'frames_with_changes': len(hit_frames), 'cost': cost, 'changes': changes}
    (out / 'changes.json').write_text(json.dumps(summary, indent=1))
    print(f'{len(changes)} changes -> {out}')
    print(f"time per picture {cost['s_per_picture']} s, peak GPU memory {cost['peak_gpu_mb']} MB "
          f"({cost['peak_gpu_reserved_mb']} MB reserved by PyTorch)")
    return summary


def mat_quat(T):
    from train import mat_to_quat
    return np.array(mat_to_quat(T[:3, :3]))


def overlay(frame, v, u, cam, K, box=None):
    """Camera image (with the synthetic box if any) and changed pixels in red."""
    from PIL import Image
    rgb = np.asarray(Image.open(frame[1]).convert('RGB'), np.float64) / 255
    if box:
        depth = np.asarray(Image.open(frame[2]), np.float64) / cam['depth_scale']
        rgb, _ = paste_box(rgb, depth, K, pose_to_c2w(frame[3]), *box)
    img = rgb.copy()
    img[v, u] = 0.35 * img[v, u] + 0.65 * np.array([1.0, 0, 0])
    return Image.fromarray((img * 255 + 0.5).astype(np.uint8))


def topdown(grid, res, ox, oy, frames, changes, synth_box, scale=4):
    """garage.pgm with the car path (grey), the changes (red appeared, blue gone), the pasted box (green)."""
    from PIL import Image, ImageDraw
    h = grid.shape[0]
    img = Image.fromarray(grid).convert('RGB').resize((grid.shape[1] * scale, h * scale), Image.NEAREST)
    d = ImageDraw.Draw(img)
    px = lambda x, y: ((x - ox) / res * scale, (h - (y - oy) / res) * scale)  # noqa: E731
    d.line([px(f[3][0], f[3][1]) for f in frames], fill=(150, 150, 150), width=2)
    if synth_box:
        cx, cy, sx, sy, _ = synth_box
        d.rectangle([px(cx - sx / 2, cy + sy / 2), px(cx + sx / 2, cy - sy / 2)], outline=(0, 170, 0), width=3)
    for c in changes:
        (cx, cy, _), (sx, sy, _) = c['centre_m'], c['size_m']
        col = (220, 0, 0) if c['type'] == 'appeared' else (0, 80, 220)
        d.rectangle([px(cx - sx / 2, cy + sy / 2), px(cx + sx / 2, cy - sy / 2)], outline=col, width=3)
    return img


# ---------- self-test (no card, no map) ----------

def selftest():
    import torch
    # Lab: white is L 100, a pure red/green pair is far apart.
    lab = srgb_to_lab(torch.tensor([[1.0, 1, 1], [1, 0, 0], [0, 1, 0]], dtype=torch.float64))
    assert abs(lab[0, 0] - 100) < 0.1 and abs(lab[0, 1]) < 0.1, lab
    assert (lab[1] - lab[2]).norm() > 100
    # Mask cleaning: a 30x30 square survives, a 15x15 one (225 px) and a speck do not.
    m = torch.zeros(100, 100, dtype=torch.bool)
    m[10:40, 10:40] = True
    m[60:75, 60:75] = True
    m[90, 5] = True
    k = big_blobs(clean(m))
    assert k[25, 25] and not k[67, 67] and not k[90, 5] and int(k.sum()) == 900, int(k.sum())
    # changed_pixels: a near box in one corner of a flat wall, same colour in the rest.
    rgb_e = torch.full((48, 64, 3), 0.5)
    depth_e = torch.full((48, 64), 3.0)
    rgb, depth = rgb_e.clone(), depth_e.clone()
    rgb[:30, :30] = torch.tensor([0.9, 0.1, 0.1])
    depth[:30, :30] = 2.0
    mask, appeared = changed_pixels(rgb, depth, rgb_e, depth_e)
    assert int(mask.sum()) == 900 and bool(appeared[mask].all())
    rgb[:30, :30] = 0.5  # same colour as before: the depth vote alone is enough
    assert int(changed_pixels(rgb, depth, rgb_e, depth_e)[0].sum()) == 900
    depth[:30, :30] = 3.0
    rgb[:30, :30] = torch.tensor([0.9, 0.1, 0.1])  # colour only (a poster): the colour vote finds it
    mask, appeared = changed_pixels(rgb, depth, rgb_e, depth_e)
    assert int(mask.sum()) == 900 and not bool(appeared.any())
    assert not changed_pixels(rgb, depth, rgb_e, depth_e, colour='off')[0].any()
    # An edge 3 px off (pose error) is not a change.
    depth_e[:, 30:] = 1.0
    rgb_e[:, 30:] = 0.2
    depth, rgb = depth_e.roll(3, 1), rgb_e.roll(3, 1)
    mask, _ = changed_pixels(rgb, depth, rgb_e, depth_e)
    assert not mask.any()
    # Box ray-cast: a camera at the origin looking along +z sees the box front face at 2 m.
    K = np.array([[50.0, 0, 32], [0, 50.0, 24], [0, 0, 1]])
    z, _ = box_depth(K, 64, 48, np.eye(4), np.array([-0.5, -0.5, 2.0]), np.array([0.5, 0.5, 3.0]))
    assert abs(z[24, 32] - 2.0) < 1e-9 and np.isinf(z[0, 0])
    p = backproject(np.array([24]), np.array([32]), np.array([2.0]), K, np.eye(4))
    assert np.allclose(p, [[0, 0, 2]])
    # Voting: a cell seen in 5 frames is a change, in 4 it is not; neighbours join into one cluster.
    shape = (10, 10)
    assert len(clusters(vote([np.array([11, 12])] * 5, shape))) == 1
    assert clusters(vote([np.array([11, 12])] * 4, shape)) == []
    assert len(clusters(vote([np.array([11])] * 5 + [np.array([55])] * 5, shape))) == 2
    # Pose refinement: a staircase of planes seen 3 cm and 0.5 deg off is pulled back.
    v, u = np.mgrid[0:48, 0:64]
    K2 = np.array([[50.0, 0, 32], [0, 50.0, 24], [0, 0, 1]])
    de_ = torch.tensor(2.0 + 0.5 * (u > 32) + 0.3 * (v > 20) + 0.01 * u, dtype=torch.float64)
    pts_ = backproject(v.ravel(), u.ravel(), de_.numpy().ravel(), K2, np.eye(4))
    a_ = np.radians(0.5)
    off = np.eye(4)
    off[:3, :3] = [[np.cos(a_), 0, np.sin(a_)], [0, 1, 0], [-np.sin(a_), 0, np.cos(a_)]]
    off[:3, 3] = [0.03, -0.01, 0.02]
    q = pts_ @ np.linalg.inv(off)[:3, :3].T + np.linalg.inv(off)[:3, 3]  # the same points seen from `off`
    dr = np.zeros((48, 64))
    pu = np.round(q[:, 0] / q[:, 2] * 50 + 32).astype(int)
    pv = np.round(q[:, 1] / q[:, 2] * 50 + 24).astype(int)
    ok = (pu >= 0) & (pu < 64) & (pv >= 0) & (pv < 48)
    dr[pv[ok], pu[ok]] = q[ok, 2]
    T = refine_pose(torch.tensor(dr), de_, K2, stride=1)
    assert np.linalg.norm(T[:3, 3] - off[:3, 3]) < 0.01, T
    print('selftest ok')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', help='3D map .ply (3D map frame)')
    ap.add_argument('--align', help='align.yaml from step 305')
    ap.add_argument('--run', help='patrol folder (TUM RGB-D with slam_poses.txt)')
    ap.add_argument('--out', help='output folder (default <run>/changes)')
    ap.add_argument('--every', type=int, default=1, help='use every n-th frame')
    ap.add_argument('--colour', choices=['add', 'veto', 'off'], default='add',
                    help='colour vote: adds pixels (default), must agree with depth, or unused')
    ap.add_argument('--no-refine', action='store_true', help='compare at the AMCL pose as is')
    ap.add_argument('--synth-box', help='cx,cy,sx,sy,h in map (m): paste a box into every frame (test)')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not (a.map and a.align and a.run):
        ap.error('give --map, --align and --run')
    box = [float(v) for v in a.synth_box.split(',')] if a.synth_box else None
    detect(a.map, a.align, a.run, a.out or Path(a.run) / 'changes', box, a.every, not a.no_refine, a.colour)


if __name__ == '__main__':
    main()
