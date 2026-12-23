#!/usr/bin/env python3
"""Show why the detector raised its alarms: numbers for every alarm, pictures for the chosen ones.

    gs/run.sh python3 gs/explain_alarms.py --map data/garage/full/gs/point_cloud.ply \
        --align data/garage/align.yaml --run data/garage/patrol_change --alarms 29,3 --out DIR
    python3 gs/explain_alarms.py --selftest

Compares each picture exactly like gs/change_detect.py, then looks only at the pixels of each alarm
(numbered as in <run>/changes/changes.json). Writes DIR/alarms.json (which vote raised it, real and
expected depth and colour) and DIR/alarm_<n>.jpg for the picture with the most pixels of that alarm:
real picture, expected picture, depth difference, place on the map. The alarm is outlined.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import change_detect as cd  # noqa: E402

DIFF_SHOW = 0.5  # m, depth difference with the strongest colour


def depth_vote(depth, depth_e, slack=cd.SLACK_PX):
    """Pixels that the depth alone calls changed, before cleaning (same test as cd.changed_pixels)."""
    import torch
    import torch.nn.functional as F
    k = 2 * slack + 1
    near = -F.max_pool2d(-torch.where(depth_e > 0, depth_e, torch.inf)[None, None], k, 1, slack)[0, 0]
    far = F.max_pool2d(depth_e[None, None], k, 1, slack)[0, 0]
    return (depth < near - cd.DEPTH_DIFF) | (depth > far + cd.DEPTH_DIFF)


def diff_colours(depth, depth_e):
    """Real minus expected depth: blue = closer than expected, red = farther, white = same, grey = no depth."""
    d = np.clip((depth - depth_e) / DIFF_SHOW, -1, 1)[..., None]
    img = np.where(d > 0, 1 - d * [0.2, 1, 1], 1 + d * [1, 0.7, 0.1])
    img[(depth <= 0) | (depth_e <= 0) | (depth > cd.MAX_DEPTH)] = 0.55
    return img


def outline(img, mask, colour=(1.0, 0.85, 0.0)):
    """Draws the border of the mask, 3 px wide."""
    import torch
    m = torch.tensor(mask)
    edge = (cd._pool(m, 7) & ~m).numpy()
    out = img.copy()
    out[edge] = colour
    return out


def panel(n, alarm, best, grid, res, ox, oy, frames):
    """2 x 2 picture: real, expected, depth difference, map."""
    from PIL import Image, ImageDraw, ImageFont
    i, mask, rgb, depth, rgb_e, depth_e, c2w = best
    top = cd.topdown(grid, res, ox, oy, frames, [alarm], None)
    draw = ImageDraw.Draw(top)
    x, y = ((c2w[0, 3] - ox) / res * 4, (grid.shape[0] - (c2w[1, 3] - oy) / res) * 4)
    look = c2w[:2, 2] / np.linalg.norm(c2w[:2, 2])
    draw.line([x, y, x + 60 * look[0], y - 60 * look[1]], fill=(0, 140, 0), width=6)
    draw.ellipse([x - 12, y - 12, x + 12, y + 12], fill=(0, 140, 0))
    top.thumbnail((640, 480))
    place = Image.new('RGB', (640, 480), 'white')
    place.paste(top, ((640 - top.width) // 2, (480 - top.height) // 2))
    tiles = [('Real picture', outline(rgb, mask)), ('Expected picture (3D map)', outline(rgb_e, mask)),
             ('Depth difference: red = farther, blue = closer', outline(diff_colours(depth, depth_e), mask, (0, 0, 0))),
             (f'Map: alarm {n}, green = robot and where it looks', np.asarray(place) / 255)]
    font = ImageFont.load_default(size=24)
    sheet = Image.new('RGB', (1290, 1034), 'white')
    draw = ImageDraw.Draw(sheet)
    for k, (text, img) in enumerate(tiles):
        x, y = (k % 2) * 650, (k // 2) * 520
        draw.text((x + 4, y + 2), text, fill='black', font=font)
        sheet.paste(Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)), (x, y + 34))
    return sheet


def explain(ply, align, run, out, alarms):
    import torch
    import yaml
    from PIL import Image
    run, out = Path(run), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cam = yaml.safe_load((run / 'camera.yaml').read_text())
    T = np.linalg.inv(cd.read_align(align))
    rend = cd.Renderer(ply, cam)
    K = rend.K[0].cpu().numpy().astype(np.float64)
    grid, res, ox, oy = cd.read_grid()
    frames = cd.frames_of(run)
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=rend.dev)  # noqa: E731

    def compare(i):
        """Same steps as cd.detect for one frame."""
        _, rgb_p, depth_p, pose = frames[i]
        rgb = np.asarray(Image.open(rgb_p).convert('RGB'), np.float64) / 255
        depth = np.asarray(Image.open(depth_p), np.float64) / cam['depth_scale']
        view = lambda c: rend(np.concatenate([(T @ c)[:3, 3], cd.mat_quat(T @ c)]))  # noqa: E731
        c2w = cd.pose_to_c2w(pose)
        c2w = c2w @ cd.refine_pose(t(depth), t(view(c2w)[1]), K)
        rgb_e, depth_e = view(c2w)
        mask, appeared = cd.changed_pixels(t(rgb), t(depth), t(rgb_e), t(depth_e))
        by_depth = depth_vote(t(depth), t(depth_e)).cpu().numpy()
        mask, appeared = mask.cpu().numpy(), appeared.cpu().numpy()
        v, u = np.nonzero(mask)
        kind = appeared[v, u].astype(int)
        p = cd.backproject(v, u, np.where(kind == 1, depth[v, u], depth_e[v, u]), K, c2w)
        col = np.floor((p[:, 0] - ox) / res).astype(int)
        row = grid.shape[0] - 1 - np.floor((p[:, 1] - oy) / res).astype(int)
        ok = (col >= 0) & (col < grid.shape[1]) & (row >= 0) & (row < grid.shape[0])
        cell = np.where(ok, row * grid.shape[1] + np.clip(col, 0, grid.shape[1] - 1), -1)
        de = (cd.srgb_to_lab(t(rgb)) - cd.srgb_to_lab(t(rgb_e))).norm(dim=-1).cpu().numpy()
        val = np.stack([by_depth[v, u], depth[v, u], depth_e[v, u], de[v, u], rgb[v, u].mean(1), rgb_e[v, u].mean(1)], 1)
        return v, u, kind, cell, val, (rgb, depth, rgb_e, depth_e, c2w)

    t0 = time.time()
    seen = [compare(i)[:5] for i in range(len(frames))]
    each = (time.time() - t0) / len(frames)
    changes = json.loads((run / 'changes/changes.json').read_text())['changes']
    found = [(k, c) for k in (1, 0) for c in cd.clusters(cd.vote([s[3][(s[2] == k) & (s[3] >= 0)] for s in seen], grid.shape))]
    if [len(c) for _, c in found] != [c['cells'] for c in changes]:
        raise SystemExit('the alarms differ from changes.json: run gs/change_detect.py again first')
    table = []
    for n, (k, cells) in enumerate(found):
        hit = [(s[2] == k) & np.isin(s[3], cells) for s in seen]
        val = np.concatenate([s[4][h] for s, h in zip(seen, hit)])
        m = np.median(val, 0)
        i = int(np.argmax([h.sum() for h in hit]))
        table.append({'alarm': n, 'type': changes[n]['type'], 'centre_m': changes[n]['centre_m'], 'cells': len(cells),
                      'pixels': len(val), 'share_by_depth': round(float(val[:, 0].mean()), 2),
                      'median_real_depth_m': round(float(m[1]), 2), 'median_expected_depth_m': round(float(m[2]), 2),
                      'median_depth_difference_m': round(float(np.median(val[:, 1] - val[:, 2])), 3),
                      'median_colour_difference': round(float(m[3]), 1),
                      'brightness_real_expected': [round(float(m[4]), 2), round(float(m[5]), 2)],
                      'picture': frames[i][0]})
        if n in alarms:
            mask = np.zeros((rend.H, rend.W), bool)
            mask[seen[i][0][hit[i]], seen[i][1][hit[i]]] = True
            panel(n, changes[n], (i, mask, *compare(i)[5]), grid, res, ox, oy, frames).save(out / f'alarm_{n}.jpg', quality=88)
    (out / 'alarms.json').write_text(json.dumps(table, indent=1))
    for r in table:
        print(r)
    print(f'time per picture {each:.3f} s, peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB')


def selftest():
    import torch
    e = torch.full((40, 40), 3.0)
    r = e.clone()
    r[:20] = 2.0
    r[30:] = 3.1  # inside the 15 cm limit
    v = depth_vote(r, e)
    assert v[:20].all() and not v[20:].any()
    img = diff_colours(np.array([[2.0, 3.0, 4.0, 0.0]]), np.full((1, 4), 3.0))[0]
    assert img[0, 2] > img[0, 0] and np.allclose(img[1], 1) and img[2, 0] > img[2, 2] and np.allclose(img[3], 0.55)
    m = np.zeros((20, 20), bool)
    m[8:12, 8:12] = True
    o = outline(np.zeros((20, 20, 3)), m)
    assert not o[m].any() and o[6, 9].any() and not o[0, 0].any()
    print('selftest ok')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map')
    ap.add_argument('--align')
    ap.add_argument('--run', help='patrol folder that already has changes/changes.json')
    ap.add_argument('--alarms', default='', help='alarm numbers to draw, like 29,3')
    ap.add_argument('--out')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not (a.map and a.align and a.run and a.out):
        ap.error('give --map, --align, --run and --out')
    explain(a.map, a.align, a.run, a.out, [int(n) for n in a.alarms.split(',') if n])


if __name__ == '__main__':
    main()
