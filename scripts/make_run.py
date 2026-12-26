#!/usr/bin/env python3
"""Writes the run file of one run: its seed and every value that the seed picked.

  make_run.py --seed 12 --kind learn_light    writes ws/data/runs/learn_light_12.yaml
  make_run.py --seed 121 --kind test --faults pump_2_cover panel_switch_2
                                              the same run with these faults, in test_121_faults.yaml
  make_run.py --name test_missing_2           a run of config/run_list.yaml, in ws/data/runs/test_missing_2.yaml
  make_run.py --selftest

kind: learn_same, learn_light, tune, test or map. Seed 0 and the kind map give the frozen room, unchanged,
with the normal route and speed and camera noise of middle strength. The kind map drives a second lap, 10 cm further in.
Faults are chosen by name from config/faults.yaml, only for the kinds test and tune. The healthy twin of a run
with faults has the same seed and kind, and the same run file without `faults`.
The ranges are in config/runs.yaml. Values that are only for testing are refused for every other kind.
Needs the image ros2_car:jazzy, see README.md. sim.launch.py run:=<file> puts the values into the room.
"""
import argparse
import copy
import math
import pathlib
import random

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
ROUTE = yaml.safe_load((ROOT / 'ws/src/ros2_car_description/worlds/pump_room.yaml').read_text())['loop_route']
KINDS = ('learn_same', 'learn_light', 'tune', 'test', 'map')


def pick_light(rng, kind, config):
    setting = rng.choice(config['kinds'][kind]['light'])
    choice = config['test_only']['light'] if setting == 'test_only' else config['light'][setting]
    light = {'setting': setting, 'brightness': 1.0, 'lamp_off': None}
    if choice:
        how = rng.choice(sorted(choice))
        if how == 'brightness':
            light['brightness'] = round(rng.uniform(*choice['brightness']), 3)
        else:
            light['lamp_off'] = rng.choice(choice['one_off'])
    return light


def fits(how, limits, most):
    if math.hypot(how['x'], how.get('y', 0)) > most:
        return False
    if 'half' not in limits:
        return True
    long, wide = limits['half']
    turn = math.radians(abs(how['turn']))
    reach = long * math.sin(turn) + wide * math.cos(turn)
    low, high = limits['room_y']
    return low <= how['y'] - reach and how['y'] + reach <= high


def pick_things(rng, config):
    things = {}
    for name, limits in config['things'].items():
        while name not in things:
            how = {k: round(rng.uniform(*limits[k]), 1 if k == 'turn' else 3) for k in ('x', 'y', 'turn') if k in limits}
            if 'leans' in limits:
                how['y'] = round(limits['leans'] * (math.cos(math.radians(how['turn'])) - 1), 3)
            if fits(how, limits, config['most_moved']):
                things[name] = how
    return things


def pick_marks(rng, kind, config):
    marks = config['marks']
    usual = marks['usual']
    rule, places = usual, usual['places']
    if config['kinds'][kind]['marks'] == 'test_only':
        rule = config['test_only']['marks']
        places = places + rule['places']
    if rng.random() >= rule['chance']:
        return []
    found = []
    for x, y in rng.sample(places, rng.randint(1, rule['most'])):
        found.append({'picture': rng.choice(marks['pictures']),
                      'x': round(x + rng.uniform(-marks['shift'], marks['shift']), 3),
                      'y': round(y + rng.uniform(-marks['shift'], marks['shift']), 3),
                      'size': round(rng.uniform(*marks['size']), 2), 'turn': round(rng.uniform(0, 360), 1)})
    return found


def pick_drive(rng, kind, config):
    setting = rng.choice(config['kinds'][kind]['speed'])
    ranges = config['test_only']['drive'] if setting == 'test_only' else config['drive'][setting]
    drive = {name: round(rng.uniform(*limits), 3) for name, limits in ranges.items()}
    drive['route'], most = [], config['drive']['corner_moved']
    while len(drive['route']) < len(ROUTE):
        x, y = (round(rng.uniform(-most, most), 3) for _ in 'xy')
        if math.hypot(x, y) <= most:
            corner = ROUTE[len(drive['route'])]
            drive['route'].append({**corner, 'x': round(corner['x'] + x, 3), 'y': round(corner['y'] + y, 3)})
    return drive


def second_lap(inside):
    """The normal route with every corner `inside` metres nearer to the middle of the room, along x and along y."""
    middle = {k: sum(p[k] for p in ROUTE) / len(ROUTE) for k in 'xy'}
    return [{**p, **{k: round(p[k] + math.copysign(inside, middle[k] - p[k]), 3) for k in 'xy'}} for p in ROUTE]


def pick_noise(rng, kind, config):
    setting = rng.choice(config['kinds'][kind]['noise'])
    ranges = config['test_only']['noise'] if setting == 'test_only' else config['noise'][setting]
    return {name: round(rng.uniform(*limits), 4) for name, limits in ranges.items()}


def test_only_values(run, config):
    """Looks at the values themselves, so a wrong line in the config cannot let one through."""
    only, light, found = config['test_only'], run['light'], []
    low, high = only['light']['brightness']
    if low <= light['brightness'] <= high:
        found.append(f'brightness {light["brightness"]}')
    if light['lamp_off'] in only['light']['one_off']:
        found.append(f'lamp {light["lamp_off"]} off')
    if len(run['marks']) > config['marks']['usual']['most']:
        found.append(f'{len(run["marks"])} marks')
    near = config['marks']['shift'] + 0.001
    found += [f'a mark at {x}, {y}' for x, y in only['marks']['places'] for m in run['marks']
              if abs(m['x'] - x) <= near and abs(m['y'] - y) <= near]
    if run['drive']['speed'] < only['drive']['speed'][1]:
        found.append(f'speed {run["drive"]["speed"]}')
    if run['noise']['colour'] > only['noise']['colour'][0]:
        found.append(f'colour noise {run["noise"]["colour"]}')
    if run['noise']['depth'] > only['noise']['depth'][0]:
        found.append(f'depth noise {run["noise"]["depth"]}')
    return found


def make_run(seed, kind, config):
    def rng(group):
        """Each group has its own generator, so a new choice in one does not change the others."""
        return random.Random(f'{seed} {group}')

    run = {'seed': seed, 'kind': kind, 'light': {'setting': 'normal', 'brightness': 1.0, 'lamp_off': None},
           'things': {name: {k: 0.0 for k in ('x', 'y', 'turn') if k in limits or (k == 'y' and 'leans' in limits)}
                      for name, limits in config['things'].items()}, 'marks': [],
           'drive': {**config['drive']['normal'], 'route': copy.deepcopy(ROUTE)}, 'noise': dict(config['noise']['normal'])}
    if seed != 0 and kind != 'map':
        run.update(light=pick_light(rng('light'), kind, config), things=pick_things(rng('things'), config),
                   marks=pick_marks(rng('marks'), kind, config), drive=pick_drive(rng('drive'), kind, config),
                   noise=pick_noise(rng('noise'), kind, config))
    if kind == 'map':
        run['drive']['route'] += second_lap(config['drive']['map_second_lap'])
    found = test_only_values(run, config)
    if found and kind != 'test':
        raise SystemExit(f'Seed {seed}, {kind}: only for testing: {", ".join(found)}')
    return run


def with_faults(run, names):
    """The same run with these faults of config/faults.yaml in it. Without names the run stays as it is."""
    if not names:
        return run
    known = {f['name']: f for f in yaml.safe_load((ROOT / 'config/faults.yaml').read_text())['faults']}
    if len(set(names)) < len(names) or set(names) - set(known):
        raise SystemExit(f'Not in config/faults.yaml, or twice: {", ".join(names)}. Known: {", ".join(known)}')
    wrong = [n for n in names if known[n]['use'] != run['kind']]
    if wrong:
        raise SystemExit(f'Not for a run of the kind {run["kind"]}: {", ".join(wrong)}')
    return {**run, 'faults': [known[n] for n in names]}


def text(run):
    return yaml.safe_dump(run, sort_keys=False)


def test_values(config):
    learned = set()
    for seed in range(1, 1001):
        for kind in KINDS:
            run = make_run(seed, kind, config)
            assert text(run) == text(make_run(seed, kind, config)), 'the same seed gave another file'
            light = run['light']
            if kind in ('learn_same', 'map'):
                assert (light['brightness'], light['lamp_off']) == (1.0, None), run
            elif kind != 'test':  # the numbers of the plan, on purpose not read from the config
                assert 0.75 <= light['brightness'] <= 1.15 and light['lamp_off'] in (None, 1, 2, 5), run
                learned.add(light['lamp_off'])
            assert len(run['marks']) <= {'test': 2, 'map': 0}.get(kind, 1), run
            for how in run['things'].values():
                assert math.hypot(how['x'], how.get('y', 0)) <= 0.15 and abs(how['turn']) <= 20, run
            drive, noise = run['drive'], run['noise']
            slowest, noisiest, deepest = (0.20, 3.5, 0.004) if kind == 'test' else (0.25, 2.5, 0.002)
            assert slowest <= drive['speed'] <= 0.32 and 0.35 <= drive['turn_speed'] <= 0.45, run
            assert 1 <= noise['colour'] <= noisiest and 0.002 <= noise['depth'] <= deepest, run
            if kind == 'map':
                assert drive['route'] == ROUTE + second_lap(0.1), run
                continue
            moved = [math.dist((a['x'], a['y']), (b['x'], b['y'])) for a, b in zip(drive['route'], ROUTE, strict=True)]
            assert all(p['spin'] for p in drive['route']) and max(moved) <= 0.1 + 1e-9, run
            assert max(moved) > 0, run
    assert learned == {None, 1, 2, 5}, learned
    assert [(p['x'], p['y']) for p in second_lap(0.1)] == [(7.0, 0.1), (7.0, 5.6), (0.1, 5.6), (0.1, 0.1)]
    share = {kind: sum(bool(make_run(s, kind, config)['marks']) for s in range(1, 1001)) / 1000 for kind in ('learn_same', 'test')}
    assert abs(share['learn_same'] - 0.25) < 0.05 and abs(share['test'] - 0.5) < 0.05, share

    # Every way to let a test-only value into learning must be refused.
    def let_in(change):
        wrong = copy.deepcopy(config)
        change(wrong)
        try:
            for seed in range(1, 1001):
                for kind in ('learn_same', 'learn_light', 'tune'):
                    make_run(seed, kind, wrong)
        except SystemExit:
            return False
        return True
    assert not let_in(lambda c: c['kinds']['learn_light']['light'].append('test_only')), 'test-only light'
    assert not let_in(lambda c: c['light']['different'].update(brightness=[0.6, 1.15])), 'test-only brightness'
    assert not let_in(lambda c: c['light']['different']['one_off'].append(3)), 'test-only lamp'
    assert not let_in(lambda c: c['kinds']['learn_same'].update(marks='test_only')), 'test-only marks'
    assert not let_in(lambda c: c['kinds']['tune']['speed'].append('test_only')), 'test-only speed'
    assert not let_in(lambda c: c['kinds']['tune']['noise'].append('test_only')), 'test-only noise'
    assert not let_in(lambda c: c['noise']['usual'].update(depth=[0.002, 0.003])), 'test-only depth noise'

    # A new choice in one group leaves the others alone.
    other = copy.deepcopy(config)
    other['marks']['usual']['chance'] = 1
    other['things']['bucket']['x'] = [0, 0.01]
    for seed in range(1, 50):
        a, b = make_run(seed, 'learn_light', config), make_run(seed, 'learn_light', other)
        assert a['light'] == b['light'] and b['marks'] and a['things'] != b['things']
        assert (a['drive'], a['noise']) == (b['drive'], b['noise'])
    print('ok    1000 seeds of each kind: same file again, no test-only value outside `test`, at most 15 cm and 20 degrees, corners at most 10 cm')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--kind', choices=KINDS)
    parser.add_argument('--faults', nargs='+', default=[], metavar='NAME', help='names from config/faults.yaml')
    parser.add_argument('--name', help='a run of config/run_list.yaml; gives seed, kind and faults')
    parser.add_argument('--out', type=pathlib.Path, help='default: ws/data/runs/<kind>_<seed>.yaml, or ..._faults.yaml')
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / 'config/runs.yaml').read_text())
    if args.selftest:
        test_values(config)
        from test_run_world import test_world
        test_world(config)
        return
    if args.name:
        if args.seed is not None or args.kind or args.faults:
            parser.error('--name gives seed, kind and faults already')
        runs = {r['name']: r for r in yaml.safe_load((ROOT / 'config/run_list.yaml').read_text())['runs']}
        if args.name not in runs:
            parser.error(f'{args.name} is not in config/run_list.yaml')
        args.seed, args.kind, args.faults = (runs[args.name].get(k, []) for k in ('seed', 'kind', 'faults'))
    if args.seed is None or args.kind is None:
        parser.error('give --seed and --kind')
    run = with_faults(make_run(args.seed, args.kind, config), args.faults)
    name = f'{args.kind}_{args.seed}{"_faults" if args.faults else ""}'
    out = args.out or ROOT / f'ws/data/runs/{args.name or name}.yaml'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text(run))
    print(f'{out}\n{text(run)}', end='')


if __name__ == '__main__':
    main()
