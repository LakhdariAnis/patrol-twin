#!/usr/bin/env python3
"""Makes the list of all runs in config/run_list.yaml, and checks the world and the route of each seed.

  make_run_list.py           writes the list; stops when it is there already, because it also holds the faults
  make_run_list.py --check   checks the list that is there; exit code 1 when a run is not good

Each run takes the next number as its seed. A seed is thrown away when its values do not fit the run, or when
something stands too close to its route; the list keeps the reason. Needs the image ros2_car:jazzy, see
README.md. About 10 seconds.
"""
import argparse
import copy
import sys

import yaml
from make_run import ROOT, ROUTE, make_run, test_only_values

sys.path.insert(0, str(ROOT / 'ws/src/ros2_car_bringup/scripts'))
from check_route import NORMAL_LIMIT, RUN_LIMIT, nearest, route_points  # noqa: E402
from run_world import change, load  # noqa: E402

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
        """(metres, name) of the thing nearest to the route of this run, and how near it may be."""
        key = run['kind'], run['seed']
        if key not in self.known:
            world = copy.deepcopy(self.tree).find('world')
            change(world, run)
            corners = run['drive']['route']
            self.known[key] = (*nearest(world, str(PACKAGE / 'models'), route_points(corners, self.start))[0],
                               NORMAL_LIMIT if corners == ROUTE else RUN_LIMIT)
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
        run = make_run(entry['seed'], kind, config)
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
