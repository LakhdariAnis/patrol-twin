#!/usr/bin/env python3
"""Makes the list of all runs in config/run_list.yaml, and checks the world and the route of each seed.

  make_run_list.py           writes the list; stops when it is there already, because it also holds the faults
  make_run_list.py --check   checks the list that is there; exit code 1 when a run is not good

Each run takes the next number as its seed. A seed is thrown away when its values do not fit the run, or when
something stands too close to its route; the list keeps the reason. Needs the image ros2_car:jazzy, see
README.md. About 10 seconds. --check also checks config/faults.yaml and that both lists name the same faults.
"""
import argparse
import copy
import math
import sys
from collections import Counter

import yaml
from make_run import ROOT, ROUTE, make_run, test_only_values, with_faults

sys.path.insert(0, str(ROOT / 'ws/src/ros2_car_bringup/scripts'))
from check_route import NORMAL_LIMIT, PUDDLE_LIMIT, RUN_LIMIT, nearest, nearest_puddles, route_points  # noqa: E402
from run_world import CART, TOOLS, change, load  # noqa: E402

LIST = ROOT / 'config/run_list.yaml'
PACKAGE = ROOT / 'ws/src/ros2_car_description'
HEAD = '''# All runs of the project plan (Part B, step 1), in the order of recording. Made by scripts/make_run_list.py.
# kind and seed give the run file: make_run.py --kind <kind> --seed <seed>. twin: the run with the same seed; only the
# faults differ. faults: names from config/faults.yaml, for the runs that have them.
# Learning, tuning and test runs never share a seed. The seeds that were thrown away, with the reason, are at the end.
'''
# (name, kind, light, unseen, with faults and a healthy twin). The numbers of runs and lights are in the plan.
# unseen: has values that are only for testing. Some test runs have none, so that the two groups can be compared.
PLAN = [('map', 'map', 'normal', False, False)]
PLAN += [(f'learn_same_{i}', 'learn_same', 'normal', False, False) for i in range(1, 6)]
PLAN += [(f'learn_light_{i}', 'learn_light', 'different', False, False) for i in range(1, 6)]
PLAN += [('tune_healthy', 'tune', 'normal', False, False), ('tune_faults', 'tune', 'different', False, True)]
PLAN += [(f'test_healthy_{i + 1}', 'test', light, unseen, False) for i, (light, unseen) in enumerate(
    (('normal', False), ('normal', True), ('different', False), ('test_only', True), ('test_only', True)))]
PLAN += [(f'test_{fault}_{i + 1}', 'test', light, light == 'test_only', True) for fault in ('missing', 'tool', 'puddle')
         for i, light in enumerate(('normal', 'different', 'test_only'))]


class Room:
    def __init__(self):
        self.start = yaml.safe_load((PACKAGE / 'worlds/pump_room.yaml').read_text())['robot_start']
        self.tree = load(str(PACKAGE / 'worlds/pump_room.sdf'))  # slow, so once for all runs
        self.known = {}

    def check(self, run):
        """(metres, name) of the thing with the least room to the route of this run, and how near it may be."""
        key = run['kind'], run['seed'], *(f['name'] for f in run.get('faults', []))
        if key not in self.known:
            world = copy.deepcopy(self.tree).find('world')
            change(world, run)
            corners = run['drive']['route']
            route, limit = route_points(corners, self.start), NORMAL_LIMIT if corners == ROUTE else RUN_LIMIT
            found = [(*nearest(world, str(PACKAGE / 'models'), route)[0], limit)]
            found += [(*puddle, PUDDLE_LIMIT) for puddle in nearest_puddles(world, route)]
            self.known[key] = min(found, key=lambda f: f[0] - f[2])
        return self.known[key]


def misfit(run, light, unseen, config):
    if run['light']['setting'] != light:
        return 'another light than the run needs'
    if bool(test_only_values(run, config)) != unseen:
        return 'no value that is only for testing' if unseen else 'a value that is only for testing'
    return None


def pick_seeds(config, check):
    runs, thrown, seed = [], {}, 0
    for name, kind, light, unseen, with_faults in PLAN:
        while True:
            seed += 1
            run = make_run(seed, kind, config)
            why = misfit(run, light, unseen, config)
            if not why:
                metres, thing, limit = check(run)
                if metres >= limit:
                    break
                why = f'{thing} closer than {limit} m to its route'
            thrown.setdefault(why, []).append(seed)
        entry = {'name': name, 'kind': kind, 'seed': seed, 'twin': None}
        if with_faults:
            entry['twin'] = f'{name}_twin'
            runs += [{**entry, 'faults': []}, {**entry, 'name': entry['twin'], 'twin': name}]
        else:
            runs.append(entry)
    return {'runs': runs, 'thrown_away': thrown}


def check_faults(runs, faults, facts, marks):
    """The numbers of the plan, the places, and the same faults in config/faults.yaml and in the list of runs.

    marks: the places of the harmless dry marks; no puddle may lie there.
    """
    assert len({f['name'] for f in faults}) == len(faults), 'a fault stands twice in config/faults.yaml'
    for run in runs:
        named = [f['name'] for f in faults if f['run'] == run['name']]
        assert sorted(named) == sorted(run.get('faults', [])), f'{run["name"]}: other faults than in config/faults.yaml'
    for fault in faults:
        name, (x, y, _), (sx, sy, _) = fault['name'], fault['place'], fault['size']
        room = facts['room']  # 2 cm: a wall valve is let into its wall a little, and the numbers are rounded
        assert room['x_min'] - 0.02 <= x - sx / 2 and x + sx / 2 <= room['x_max'] + 0.02 \
            and room['y_min'] - 0.02 <= y - sy / 2 and y + sy / 2 <= room['y_max'] + 0.02, f'{name}: outside the room'
        kind, = (z['kind'] for z in facts['zones'] if z['x_min'] <= x < z['x_max'] and z['y_min'] <= y < z['y_max'])
        assert fault['zone'] == kind, f'{name}: stands in a {kind} zone'
        assert name not in ('bucket', 'broom', 'hose', CART, *TOOLS), f'{name}: a loose thing is never a fault'
        wanted = 'tune_faults' if fault['use'] == 'tune' else f'test_{fault["type"]}_'
        assert fault['use'] in ('tune', 'test') and fault['run'].startswith(wanted), f'{name}: wrong run or use'
        if 'was' in fault:
            assert math.dist(fault['was'][:2], (x, y)) >= 1, f'{name}: moved by less than 1 m'
        if fault['type'] == 'puddle':
            assert all(math.dist((x, y), m) - fault['long'] / 2 >= 0.6 for m in marks), f'{name}: at the place of a dry mark'
    for kind in ('missing', 'tool', 'puddle'):
        test = [f for f in faults if f['type'] == kind and f['use'] == 'test']
        assert Counter(f['zone'] for f in test) == {'quiet': 5, 'noisy': 5}, f'{kind}: not 5 quiet and 5 noisy'
        assert [sum(f['run'].endswith(f'_{i}') for f in test) for i in (1, 2, 3)] == [4, 3, 3], f'{kind}: not 4, 3 and 3'
        assert sum(f['type'] == kind and f['use'] == 'tune' for f in faults) == 2, f'{kind}: not 2 for tuning'
    # A moved tool has two places: where it stands now, and where it is missing.
    near = [(a['name'], b['name']) for a in faults for b in faults if a['use'] == 'tune' and b['use'] == 'test'
            for p in (a['place'], a.get('was')) for q in (b['place'], b.get('was')) if p and q and math.dist(p, q) < 1]
    assert not near, f'tuning faults at the place of a test fault: {near}'


def check_list(found, config, check):
    """Prints a line per run. False when a run is not good."""
    names = {run['name']: run for run in found['runs']}
    wanted = {name: how for name, *how in PLAN}
    wanted.update({f'{name}_twin': (*how, False) for name, *how, faults in PLAN if faults})
    assert len(names) == len(found['runs']) == 37 and set(names) == set(wanted), 'not the runs of the plan'
    users, good = {}, True
    for name, entry in names.items():
        kind, light, unseen, faults = wanted[name]
        assert (entry['kind'], 'faults' in entry) == (kind, faults), f'{name}: wrong kind, or faults in a healthy run'
        users.setdefault(entry['seed'], set()).add(name)
        if entry['twin']:
            assert names[entry['twin']]['twin'] == name and names[entry['twin']]['seed'] == entry['seed'], f'{name}: wrong twin'
        run = with_faults(make_run(entry['seed'], kind, config), entry.get('faults', []))
        why = misfit(run, light, unseen, config)
        assert not why, f'{name}, seed {entry["seed"]}: {why}'
        metres, thing, limit = check(run)
        good &= metres >= limit
        only = test_only_values(run, config)
        print(f'{"ok  " if metres >= limit else "FAIL"}  {name:<20} seed {entry["seed"]:<3} {metres:.3f} m  {thing:<28} '
              f'{run["light"]["setting"]:<10}{run["drive"]["speed"]:.3f} m/s  noise {run["noise"]["colour"]:.2f}'
              + (f'  only for testing: {", ".join(only)}' if only else ''))
    for seed, same in users.items():
        assert len(same) == 1 or same == {n for m in same for n in (m, names[m]['twin'])}, f'seed {seed} is shared: {same}'
    return good


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / 'config/runs.yaml').read_text())
    if not args.check and LIST.exists():
        raise SystemExit(f'{LIST} is there already. Delete it yourself to make a new one, or use --check.')
    room = Room()
    found = yaml.safe_load(LIST.read_text()) if args.check else pick_seeds(config, room.check)
    if args.check:
        faults = yaml.safe_load((ROOT / 'config/faults.yaml').read_text())['faults']
        marks = config['marks']['usual']['places'] + config['test_only']['marks']['places']
        check_faults(found['runs'], faults, yaml.safe_load((PACKAGE / 'worlds/pump_room.yaml').read_text()), marks)
        print(f'ok    {len(faults)} faults: ' + ', '.join(
            f'{n} {use} {zone} {kind}' for (kind, use, zone), n in sorted(Counter((f['type'], f['use'], f['zone']) for f in faults).items())))
    good = check_list(found, config, room.check)
    if not args.check:
        def line(value):
            return yaml.safe_dump(value, sort_keys=False, default_flow_style=True, width=9999).strip()
        LIST.write_text(HEAD + 'runs:\n' + ''.join(f'- {line(run)}\n' for run in found['runs'])
                        + ('thrown_away:\n' if found['thrown_away'] else 'thrown_away: {}\n')
                        + ''.join(f'  {why}: {line(seeds)}\n' for why, seeds in found['thrown_away'].items()))
        assert yaml.safe_load(LIST.read_text()) == found
    print(f'{len(found["runs"])} runs, {len({r["seed"] for r in found["runs"]})} seeds, {sum(map(len, found["thrown_away"].values()))} thrown away')
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main())
