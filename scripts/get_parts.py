#!/usr/bin/env python3
"""Downloads small 3D parts for the machines (valves, gauge, taps, grid) into data/candidates/parts/<name>.glb.

The models are from Sketchfab, licence CC BY 4.0 (checked at Sketchfab on 2026-12-25). Sketchfab itself wants a login,
so the files come from Objaverse, a public copy of its free models. Makers and links: data/candidates/CREDITS.txt.
Files that are complete are kept. Usage: scripts/get_parts.py
"""
import pathlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SOURCE = 'https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs'
PARTS = {
    'check_valve': '000-158/4838b7ede2df4d879a56fe769b5ff3e3',
    'gauge_steel': '000-129/2d8da64ae6734d0ca08eba1a011a03f3',
    'gauge_brass': '000-120/95cf5b63b15549a2a173bb480577b6a9',
    'tap_rusty': '000-134/8ae753ddcfcc4f3a9830d6bec7925017',
    'tap_lever': '000-093/b0773be701fc4c6ba7fc0c3389bd5c79',
    'tap_wheel': '000-001/5dbc9dba265a49879d9b890a135c6225',
    'valve_orange_lever': '000-105/4e3ad853ade140eba4f6f88830718ab3',
    'floor_grid': '000-148/447bd0a790f8453cb4c4e50c02ab7618',
    'motor_with_plate': '000-098/66b2ea9eb6e5468d91d814395036a537',
    'cable_gland': '000-107/6f4910bbd51e4d5ba71512cd72e7440c',
}
TARGET = pathlib.Path(__file__).resolve().parent.parent / 'data/candidates/parts'


def complete(data):
    """A .glb file starts with "glTF" and says its own length."""
    return data[:4] == b'glTF' and int.from_bytes(data[8:12], 'little') == len(data)


def fetch(job):
    name, place = job
    path = TARGET / f'{name}.glb'
    if not (path.is_file() and complete(path.read_bytes())):
        request = urllib.request.Request(f'{SOURCE}/{place}.glb', headers={'User-Agent': 'curl/8'})
        data = urllib.request.urlopen(request, timeout=120).read()
        if not complete(data):
            raise SystemExit(f'{name}: the download is damaged, run again')
        path.write_bytes(data)
    return path.stat().st_size


if __name__ == '__main__':
    TARGET.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        print(f'{len(PARTS)} parts, {sum(pool.map(fetch, PARTS.items())) / 1e6:.0f} MB in {TARGET}')
