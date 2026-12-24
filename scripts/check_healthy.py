#!/usr/bin/env python3
"""Checks that the world of a run is healthy: the frozen room, changed only by the run's own values, without a fault.

  check_healthy.py <recording>              reads world.sdf and run.yaml in the folder of a recording
  check_healthy.py <world.sdf> <run.yaml>
  check_healthy.py --selftest

world.sdf is the finished world that Gazebo got; record_drive.sh keeps it with every recording. Exit code 1 when a
part is missing, added or changed, when the run file holds faults, or when the room files are not the frozen ones.
Rule 4 of the plan: no test fault is in the room during healthy patrols. So every healthy run must pass.
Needs the image ros2_car:jazzy, see README.md.
"""
import copy
import pathlib
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'ws/src/ros2_car_bringup/scripts'))
from run_world import CART, TOOLS, add_fault, change, load  # noqa: E402

WORLD = str(ROOT / 'ws/src/ros2_car_description/worlds/pump_room.sdf')
LOOSE = {'bucket', 'broom', 'hose', CART, *TOOLS}


def parts(world):
    """Everything that stands in the world, by its kind and name, as plain text to compare."""
    found = {}
    for item in world:
        name = item.get('name') or item.findtext('name') or item.findtext('uri') or ''
        text = ET.canonicalize(ET.tostring(item, encoding='unicode'), strip_text=True)
        found.setdefault((item.tag, name), []).append(text)
    return found


def differences(world, wanted):
    """{name: missing, added or changed} of everything in `world` that is not as in `wanted`."""
    a, b = parts(world), parts(wanted)
    return {(name or tag): 'missing' if (tag, name) not in a else 'added' if (tag, name) not in b else 'changed'
            for tag, name in sorted({*a, *b}) if a.get((tag, name)) != b.get((tag, name))}


def shadows_off(world):
    for tag in (*world.iter('cast_shadows'), *world.iter('shadows')):
        tag.text = 'false'


def problems(world, run, room):
    """What is wrong in a healthy world; empty when it is good. room: the frozen world, it stays as it is."""
    room, found = copy.deepcopy(room), {}
    if run.get('faults'):
        found.update({f['name']: 'a fault in the run file' for f in run['faults']})
    if not any(tag.text == 'true' for tag in (*world.iter('cast_shadows'), *world.iter('shadows'))):
        shadows_off(room)  # the low quality mode
    # First without change(), so that a mistake in it cannot hide: only these may differ from the frozen room at all.
    marks = {f'dry_mark_{i + 1}': 'added' for i in range(len(run['marks']))}
    for name, how in differences(world, room).items():
        if marks.get(name) != how and not (how == 'changed' and (name in LOOSE or name.startswith('lamp_'))):
            found.setdefault(name, how)
    change(room, {**run, 'faults': []})
    for name, how in differences(world, room).items():
        found.setdefault(name, f'{how}, not as the run file says')
    return found


def frozen():
    return subprocess.run(['sha256sum', '-c', '--quiet', 'config/room.sha256'], cwd=ROOT).returncode == 0


def selftest():
    import numpy as np
    from make_run import make_run, with_faults
    from test_run_world import mesh_pieces, matrix
    config, faults, runs = (yaml.safe_load((ROOT / f'config/{name}.yaml').read_text()) for name in ('runs', 'faults', 'run_list'))
    faults, runs = faults['faults'], {run['name']: run for run in runs['runs']}
    room = load(WORLD).find('world')

    def world_of(run):
        world = copy.deepcopy(room)
        change(world, run)
        return ET.fromstring(ET.tostring(world))  # through text, as in a file

    def box(world, name):
        """Middle and size of the part as it stands in this world."""
        part, = (i for i in world if name in (i.get('name'), i.findtext('name')))
        turn = matrix(part.find('pose'))
        if part.tag == 'model':  # a puddle
            points = np.array([[*map(float, p.text.split()), 0] for p in part.iter('point')])
        else:
            points = np.concatenate(mesh_pieces(part.findtext('uri').split('/')[-1]))
        points = points @ turn[:3, :3].T + turn[:3, 3]
        low, high = points.min(axis=0), points.max(axis=0)
        return (low + high) / 2, high - low

    # place and size in config/faults.yaml, against the shape of the part
    how = {}
    for fault in faults:
        world = copy.deepcopy(room)
        if fault['type'] != 'missing':
            add_fault(world, fault)
        middle, size = box(world, fault['name'])
        assert np.allclose(middle, fault['place'], atol=0.011) and np.allclose(size, fault['size'], atol=0.011), (fault, middle, size)
        assert -0.01 < middle[2] - size[2] / 2 < 1.6, f'{fault["name"]}: in the floor, or too high for the camera'
        if fault['type'] == 'tool':
            assert ('was' in fault) != ('model' in fault), f'{fault["name"]}: either new or moved'
        if 'was' in fault:
            assert np.allclose(box(room, fault['name'])[0], fault['was'], atol=0.011), fault
        how[fault['name']] = {'missing': 'missing', 'puddle': 'added'}.get(fault['type'], 'added' if 'model' in fault else 'changed')

    healthy = 0
    for name, entry in runs.items():
        run = make_run(entry['seed'], entry['kind'], config)
        world = world_of(run)
        if entry.get('faults'):
            twin, ill = run, with_faults(run, entry['faults'])
            assert {k: v for k, v in ill.items() if k != 'faults'} == twin and 'faults' not in twin
            assert differences(world_of(ill), world) == {n: how[n] for n in entry['faults']}, f'{name}: more differs than the faults'
            assert set(entry['faults']) <= set(problems(world_of(ill), ill, room)), f'{name}: passes with its faults'
        elif 'faults' not in entry:
            assert problems(world, run, room) == {}, f'{name}: {problems(world, run, room)}'
            healthy += 1
    print(f'ok    {healthy} healthy runs pass; the worlds of a twin pair differ only in the faults')

    for fault in faults:  # each alone, and the run file says nothing about it
        run = make_run(runs[fault['run']]['seed'], fault['use'], config)
        found = problems(world_of(with_faults(run, [fault['name']])), run, room)
        assert found == {fault['name']: how[fault['name']]}, found
    print(f'ok    each of the {len(faults)} faults alone makes the check fail, also when the run file does not name it')

    run = make_run(runs['test_healthy_4']['seed'], 'test', config)
    assert run['marks'], 'this test needs a run with a mark'

    def spoiled(spoil):
        world = world_of(run)
        spoil(world)
        return set(problems(world, run, room))

    def find(world, name):
        return next(i for i in world if name in (i.get('name'), i.findtext('name')))

    def pose(world, name):
        find(world, name).find('pose').text = '1 1 0 0 0 0'

    assert spoiled(shadows_off) == set(), 'the low quality mode must pass'
    assert spoiled(lambda w: pose(w, 'pump_2')) == {'pump_2'}
    assert spoiled(lambda w: pose(w, 'bucket')) == {'bucket'}
    assert spoiled(lambda w: w.remove(find(w, 'broom'))) == {'broom'}
    assert spoiled(lambda w: w.remove(find(w, 'dry_mark_1'))) == {'dry_mark_1'}
    assert spoiled(lambda w: w.append(copy.deepcopy(find(w, 'bucket')))) == {'bucket'}
    assert spoiled(lambda w: w.append(ET.fromstring('<model name="puddle"/>'))) == {'puddle'}
    assert spoiled(lambda w: setattr(find(w, 'lamp_2_1').find('intensity'), 'text', '9')) == {'lamp_2_1'}
    print('ok    a moved, lost, doubled or added thing and a wrong lamp are found; low quality passes')

    for names, kind in ((['pump_2_cover'], 'tune'), (['island_wheel_4'], 'test'), (['pump_2_cover'], 'learn_same'),
                        (['bucket'], 'test'), (['pump_2_cover'] * 2, 'test')):
        try:
            with_faults(make_run(1, kind, config), names)
        except SystemExit:
            continue
        raise AssertionError(f'{names} was accepted in a run of the kind {kind}')
    print('ok    refused: a test fault for tuning or learning, a tuning fault for the test, an unknown name, a name twice')

    with tempfile.TemporaryDirectory() as folder:  # the command itself, with files
        folder = pathlib.Path(folder)
        for names, code in (([], 0), (['pump_2_cover'], 1)):
            ill = with_faults(run, names)
            (folder / 'run.yaml').write_text(yaml.safe_dump(ill))
            (folder / 'world.sdf').write_text(f'<sdf>{ET.tostring(world_of(ill), encoding="unicode")}</sdf>')
            assert subprocess.run([sys.executable, __file__, folder], capture_output=True).returncode == code
    print('ok    exit code 0 for a healthy folder, 1 for one with a fault')


def main():
    if sys.argv[1:] == ['--selftest']:
        return selftest()
    if len(sys.argv) not in (2, 3) or sys.argv[1].startswith('-'):
        raise SystemExit(__doc__)
    first = pathlib.Path(sys.argv[1])
    world, run = (first, sys.argv[2]) if len(sys.argv) == 3 else (first / 'world.sdf', first / 'run.yaml')
    if not frozen():
        raise SystemExit('FAIL  the room files, or the lists of faults and runs, are not the frozen ones')
    found = problems(ET.parse(world).find('world'), yaml.safe_load(pathlib.Path(run).read_text()), load(WORLD).find('world'))
    for name, how in found.items():
        print(f'FAIL  {name}: {how}')
    if not found:
        print(f'ok    {world} is healthy')
    return 1 if found else 0


if __name__ == '__main__':
    sys.exit(main())
