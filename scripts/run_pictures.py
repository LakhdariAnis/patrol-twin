#!/usr/bin/env python3
"""The picture work of pack_run.sh and unpack_run.sh. Raw colour pictures come in through stdin.

  run_pictures.py compare <run>          are they the same as the PNG files, pixel by pixel?
  run_pictures.py write <run> [--clean] [--every <n>]
                                         write them as PNG files, with the camera noise of run.yaml;
                                         --every keeps only every n-th picture, with the same noise as in the whole run
"""
import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import yaml

COLOUR, DEPTH = 0, 1  # each picture has its own noise: seed, kind and number start the generator


def with_noise(picture, sigma, seed, kind, number):
    """Gaussian noise. sigma: one number, or one per pixel."""
    noise = np.random.default_rng([seed, kind, number]).standard_normal(picture.shape, np.float32)
    top = np.iinfo(picture.dtype).max
    return np.clip(np.rint(picture + noise * sigma), 0, top).astype(picture.dtype)


def depth_with_noise(depth, share, seed, number):
    """Noise grows with the distance. 0 means "nothing measured" and stays 0."""
    noisy = np.maximum(with_noise(depth, depth * np.float32(share), seed, DEPTH, number), 1)
    return np.where(depth == 0, depth, noisy).astype(depth.dtype)


def save(path, picture):
    # Fast compression, as in record_drive.py: PNG loses nothing at any level.
    if not cv2.imwrite(path, picture, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise SystemExit(f'cannot write {path}')


def main():
    mode, run, *options = sys.argv[1:]
    with open(f'{run}/camera.yaml') as f:
        camera = yaml.safe_load(f)
    shape = int(camera['height']), int(camera['width']), 3
    size = shape[0] * shape[1] * shape[2]
    with open(f'{run}/associations.txt') as f:
        rows = [line.split() for line in f if line.strip() and not line.startswith('#')]
    every = int(options[options.index('--every') + 1]) if '--every' in options else 1

    seed, noise = 0, {}
    if mode == 'write':
        os.mkdir(f'{run}/rgb')
        if '--clean' not in options and os.path.exists(f'{run}/run.yaml'):
            with open(f'{run}/run.yaml') as f:
                values = yaml.safe_load(f)
            if values.get('noise'):
                seed, noise = values['seed'], values['noise']

    def compare(number, rgb, depth, picture):
        stored = cv2.imread(f'{run}/{rgb}', cv2.IMREAD_UNCHANGED)
        same = stored is not None and stored.dtype == np.uint8 and np.array_equal(stored[..., ::-1], picture)
        return None if same else rgb

    def write(number, rgb, depth, picture):
        if number % every:
            os.remove(f'{run}/{depth}')
            return
        if noise.get('colour'):
            picture = with_noise(picture, noise['colour'], seed, COLOUR, number)
        save(f'{run}/{rgb}', picture[..., ::-1])
        if noise.get('depth'):
            path = f'{run}/{depth}'
            save(path, depth_with_noise(cv2.imread(path, cv2.IMREAD_UNCHANGED), noise['depth'], seed, number))

    work = {'compare': compare, 'write': write}[mode]
    wrong, waiting = [], deque()
    cv2.setNumThreads(1)
    with ThreadPoolExecutor() as pool:
        for number, (_, rgb, _, depth) in enumerate(rows):
            data = sys.stdin.buffer.read(size)
            if len(data) != size:
                raise SystemExit(f'the video has {number} pictures, the run {len(rows)}')
            waiting.append(pool.submit(work, number, rgb, depth, np.frombuffer(data, np.uint8).reshape(shape)))
            if len(waiting) > 16:  # keeps the memory small
                wrong.append(waiting.popleft().result())
        wrong += [w.result() for w in waiting]
    if sys.stdin.buffer.read(1):
        raise SystemExit(f'the video has more pictures than the run ({len(rows)})')
    wrong = [w for w in wrong if w]
    if wrong:
        raise SystemExit(f'{len(wrong)} of {len(rows)} pictures differ, the first is {wrong[0]}')
    if every > 1:
        with open(f'{run}/associations.txt', 'w') as f:
            f.writelines(' '.join(row) + '\n' for row in rows[::every])
        with open(f'{run}/part_of_run.txt', 'w') as f:
            f.write(f'every {every}th picture of {len(rows)}\n')
    if noise:
        with open(f'{run}/noise_added.txt', 'w') as f:
            f.write(f'seed {seed}, noise {noise}\n')
    print(f'{len(rows[::every])} pictures: ' + ('identical' if mode == 'compare' else f'noise {noise or "none"}'))


if __name__ == '__main__':
    main()
