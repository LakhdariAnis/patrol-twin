#!/usr/bin/env python3
"""Writes the run file of one run: its seed and every value that the seed picked.

  make_run.py --seed 12 --kind learn_light    writes ws/data/runs/learn_light_12.yaml
  make_run.py --selftest

kind: learn_same, learn_light, tune, test or map. Seed 0 and the kind map give the frozen room, unchanged.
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


def refuse_test_only(run, config):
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
    if found:
        raise SystemExit(f'Seed {run["seed"]}, {run["kind"]}: only for testing: {", ".join(found)}')


def make_run(seed, kind, config):
    def rng(group):
        """Each group has its own generator, so a new choice in one does not change the others."""
        return random.Random(f'{seed} {group}')

    run = {'seed': seed, 'kind': kind, 'light': {'setting': 'normal', 'brightness': 1.0, 'lamp_off': None},
           'things': {name: {k: 0.0 for k in ('x', 'y', 'turn') if k in limits or (k == 'y' and 'leans' in limits)}
                      for name, limits in config['things'].items()}, 'marks': []}
    if seed != 0 and kind != 'map':
        run.update(light=pick_light(rng('light'), kind, config), things=pick_things(rng('things'), config),
                   marks=pick_marks(rng('marks'), kind, config))
    if kind != 'test':
        refuse_test_only(run, config)
    return run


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
    assert learned == {None, 1, 2, 5}, learned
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

    # A new choice in one group leaves the others alone.
    other = copy.deepcopy(config)
    other['marks']['usual']['chance'] = 1
    other['things']['bucket']['x'] = [0, 0.01]
    for seed in range(1, 50):
        a, b = make_run(seed, 'learn_light', config), make_run(seed, 'learn_light', other)
        assert a['light'] == b['light'] and b['marks'] and a['things'] != b['things']
    print('ok    1000 seeds of each kind: same file again, no test-only value outside `test`, at most 15 cm and 20 degrees')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--kind', choices=KINDS)
    parser.add_argument('--out', type=pathlib.Path, help='default: ws/data/runs/<kind>_<seed>.yaml')
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / 'config/runs.yaml').read_text())
    if args.selftest:
        test_values(config)
        from test_run_world import test_world
        test_world(config)
        return
    if args.seed is None or args.kind is None:
        parser.error('give --seed and --kind')
    run = make_run(args.seed, args.kind, config)
    out = args.out or ROOT / f'ws/data/runs/{args.kind}_{args.seed}.yaml'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text(run))
    print(f'{out}\n{text(run)}', end='')


if __name__ == '__main__':
    main()
