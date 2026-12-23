#!/usr/bin/env python3
"""Downloads Poly Haven models (CC0) with 2K textures into data/candidates/polyhaven_2k/<name>/.

Only for the large things the robot passes closely; the rest stays 1K. Files that are already
there and correct are kept. Usage: scripts/get_2k_models.py
"""
import hashlib
import json
import pathlib
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

NAMES = ['modular_pipes', 'modular_industrial_pipes_01', 'old_military_compressor', 'metal_office_desk',
         'worn_metal_rack', 'utility_box_01', 'utility_box_02', 'tool_cart', 'Barrel_01', 'Barrel_02', 'barrel_03',
         'modular_electric_cables']
TARGET = pathlib.Path(__file__).resolve().parent.parent / 'data/candidates/polyhaven_2k'


def read(url):
    # The site refuses Python's default client name.
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'curl/8'}), timeout=120).read()


def fetch(job):
    path, source = job
    if not (path.is_file() and hashlib.md5(path.read_bytes()).hexdigest() == source['md5']):
        data = read(source['url'])
        if hashlib.md5(data).hexdigest() != source['md5']:
            sys.exit(f'{path.name}: the download is damaged, run again')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path.stat().st_size


jobs = []
for name in NAMES:
    main = json.loads(read(f'https://api.polyhaven.com/files/{name}'))['gltf']['2k']['gltf']
    jobs.append((TARGET / name / f'{name}.gltf', main))
    for part, source in main['include'].items():
        path = (TARGET / name / part).resolve()
        if not path.is_relative_to(TARGET / name):
            sys.exit(f'{name}: strange file path {part}')
        jobs.append((path, source))
with ThreadPoolExecutor(6) as pool:
    print(f'{len(jobs)} files, {sum(pool.map(fetch, jobs)) / 1e6:.0f} MB in {TARGET}')
