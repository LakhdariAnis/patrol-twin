#!/usr/bin/env python3
"""Downloads 2K photo textures (CC0) into data/candidates/textures_2k/<name>/: color, normal, rough, opacity (.jpg).
Masks (dust, scratches) have only opacity and normal.

From Poly Haven and ambientCG, the material for walls, floor and dirt of sprint 3. The 1K versions in
data/candidates/textures stay: make_look.py reads those. Folders that are complete are kept.
Usage: scripts/get_2k_textures.py
"""
import hashlib
import io
import json
import pathlib
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

POLYHAVEN = ['concrete_floor_worn_001', 'garage_floor', 'cracked_concrete_02', 'dirty_concrete',
             'white_plaster_02', 'painted_plaster_wall', 'peeling_painted_wall', 'painted_concrete']
AMBIENTCG = ['Concrete036', 'Tiles010', 'PaintedBricks001', 'PaintedPlaster015', 'Leaking001', 'Leaking006',
             'Leaking007', 'Leaking008', 'Leaking009', 'SurfaceImperfections003', 'SurfaceImperfections008',
             'SurfaceImperfections012', 'SurfaceImperfections015', 'Scratches002', 'Scratches005', 'MetalWalkway009']
TARGET = pathlib.Path(__file__).resolve().parent.parent / 'data/candidates/textures_2k'
KINDS = {'Color': 'color', 'NormalGL': 'normal', 'Roughness': 'rough', 'Opacity': 'opacity'}


def read(url):
    # The sites refuse Python's default client name.
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'curl/8'}), timeout=120).read()


def polyhaven(name):
    files = json.loads(read(f'https://api.polyhaven.com/files/{name}'))
    for part, kind in (('Diffuse', 'color'), ('nor_gl', 'normal'), ('Rough', 'rough')):
        source = files[part]['2k']['jpg']
        data = read(source['url'])
        if hashlib.md5(data).hexdigest() != source['md5']:
            raise SystemExit(f'{name}: the download is damaged, run again')
        yield kind, data


def ambientcg(name):
    with zipfile.ZipFile(io.BytesIO(read(f'https://ambientcg.com/get?file={name}_2K-JPG.zip'))) as pack:
        found = {KINDS.get(pathlib.PurePath(p).stem.rpartition('_')[2]): p for p in pack.namelist() if p.endswith('.jpg')}
        if 'rough' not in found:  # a mask: its colour picture is the same file as its opacity
            del found['color']
        for kind, path in found.items():  # reading a file from a zip also checks its checksum
            if kind:
                yield kind, pack.read(path)


def fetch(job):
    source, name = job
    folder = TARGET / name
    if not (folder / 'done').is_file():
        folder.mkdir(parents=True, exist_ok=True)
        for kind, data in source(name):
            (folder / f'{kind}.jpg').write_bytes(data)
        (folder / 'done').touch()
    return name, sorted(p.stem for p in folder.glob('*.jpg')), sum(p.stat().st_size for p in folder.glob('*.jpg'))


if __name__ == '__main__':
    with ThreadPoolExecutor(6) as pool:
        found = list(pool.map(fetch, [(polyhaven, n) for n in POLYHAVEN] + [(ambientcg, n) for n in AMBIENTCG]))
    for name, kinds, size in found:
        print(f'{name:26} {size / 1e6:5.1f} MB  {", ".join(kinds)}')
    print(f'{len(found)} textures, {sum(f[2] for f in found) / 1e6:.0f} MB in {TARGET}')
