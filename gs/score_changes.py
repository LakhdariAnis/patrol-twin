#!/usr/bin/env python3
"""Compare a changes.json from the detector with the true changes: found, missed, false alarms.

    python3 gs/score_changes.py data/garage/patrol_change/changes/changes.json
    python3 gs/score_changes.py --selftest

Rules:
- A true change is found when a detection of the right type (appeared or gone) has its centre within
  0.5 m of it, seen from above. The nearest one counts, and one detection can find only one change.
- A moved object also leaves an empty place (old_xy). One "gone" detection whose rectangle covers
  that place is right, so it is not a false alarm. It does not count as found either.
- Every other detection is a false alarm.
"""
import argparse
import json
import math
from pathlib import Path

MAX_DIST = 0.5  # m
TRUTH = Path(__file__).resolve().parent / 'garage_changes.json'


def distance(detection, xy):
    return math.dist(detection['centre_m'][:2], xy)


def covers(detection, xy):
    return all(abs(c - p) <= s / 2 for c, s, p in zip(detection['centre_m'], detection['size_m'], xy))


def score(detections, truth, max_dist=MAX_DIST):
    """-> dict with found {name: error in m}, missed, old_places and false_alarms (detection indices)."""
    pairs = sorted((distance(d, t['xy']), i, t['name']) for i, d in enumerate(detections) for t in truth
                   if d['type'] == t['type'] and distance(d, t['xy']) <= max_dist)
    found, used = {}, {}
    for dist, i, name in pairs:  # nearest pairs first
        if name not in found and i not in used:
            found[name], used[i] = round(dist, 3), name
    old_places = []
    for t in truth:
        spots = [i for i, d in enumerate(detections) if 'old_xy' in t and i not in used and i not in old_places
                 and d['type'] == 'gone' and covers(d, t['old_xy'])]
        if spots:
            old_places.append(min(spots, key=lambda i: distance(detections[i], t['old_xy'])))
    return {'found': found, 'found_by': {name: i for i, name in used.items()},
            'missed': [t['name'] for t in truth if t['name'] not in found], 'old_places': old_places,
            'false_alarms': [i for i in range(len(detections)) if i not in used and i not in old_places]}


def selftest():
    def det(kind, x, y, size=0.4):
        return {'type': kind, 'centre_m': [x, y, 0.1], 'size_m': [size, size, 0.2]}
    truth = [{'name': 'moved', 'type': 'appeared', 'xy': [0, 0], 'old_xy': [5, 5]},
             {'name': 'removed', 'type': 'gone', 'xy': [2, 0]},
             {'name': 'added', 'type': 'appeared', 'xy': [4, 0]}]
    dets = [det('appeared', 0.3, 0),    # near "moved", but the next one is nearer: false alarm
            det('appeared', 0.1, 0),    # finds "moved"
            det('appeared', 2, 0),      # right place, wrong type: false alarm
            det('gone', 5.1, 5),        # old place of "moved": not counted
            det('gone', 5.1, 5.1),      # a second one there: false alarm
            det('appeared', 4.6, 0)]    # 0.6 m from "added": too far, false alarm
    r = score(dets, truth)
    assert r['found'] == {'moved': 0.1} and r['found_by'] == {'moved': 1}, r
    assert r['missed'] == ['removed', 'added'] and r['old_places'] == [3], r
    assert r['false_alarms'] == [0, 2, 4, 5], r
    r = score([], truth)
    assert len(r['missed']) == 3 and r['false_alarms'] == [], r
    print('selftest ok')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('changes', nargs='?', help='changes.json from the detector')
    ap.add_argument('--truth', default=TRUTH, help='true changes (default: the old garage)')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.changes:
        ap.error('give a changes.json')
    detections = json.loads(Path(a.changes).read_text())['changes']
    truth = json.loads(Path(a.truth).read_text())['changes']
    r = score(detections, truth)
    print(f"found {len(r['found'])} of {len(truth)}")
    for name, err in r['found'].items():
        print(f'  {name}: {err} m off (detection {r["found_by"][name]})')
    print(f"missed {len(r['missed'])}" + ''.join(f'\n  {n}' for n in r['missed']))
    print(f"false alarms {len(r['false_alarms'])} (of {len(detections)} detections, "
          f"{len(r['old_places'])} at the old place of a moved object not counted)")
    out = Path(a.changes).with_name('score.json')
    out.write_text(json.dumps(r, indent=1))
    print(f'-> {out}')


if __name__ == '__main__':
    main()
