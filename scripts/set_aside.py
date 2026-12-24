#!/usr/bin/env python3
"""Sets 1 of 6 pictures of the map run aside, before any training. Writes heldout.txt into the recording.

  set_aside.py <recording>
  set_aside.py --selftest

The 3D map never trains on them: the map is scored with them, and the experiment M2 learns its normal noise from them.
They are blocks of 3 seconds, not single pictures: at 10 per second a picture is almost the same as its neighbours,
so a single one would not really be new to the map. patrol.sh does this for the map run, before packing.
"""
import pathlib
import sys

BLOCK = 30  # pictures, 3 s
ONE_OF = 6
FIRST = 3  # the block of every six that is set aside, counted from 0


def set_aside(stamps):
    return [t for i, t in enumerate(stamps) if i // BLOCK % ONE_OF == FIRST]


def main():
    if sys.argv[1:] == ['--selftest']:
        found = set_aside(list(range(3600)))
        assert len(found) == 600 and found[:2] == [90, 91] and found[29:31] == [119, 270]
        print('selftest ok')
        return
    if len(sys.argv) != 2 or sys.argv[1].startswith('-'):
        raise SystemExit(__doc__)
    run = pathlib.Path(sys.argv[1])
    stamps = [line.split()[0] for line in (run / 'associations.txt').read_text().splitlines()
              if line.strip() and not line.startswith('#')]
    found = set_aside(stamps)
    with open(run / 'heldout.txt', 'x') as f:  # never a second choice for the same recording
        f.write(f'# {len(found)} of {len(stamps)} pictures that the 3D map never trains on: 3 seconds of every 18.\n'
                '# Chosen by scripts/set_aside.py before any training. Files: rgb/<stamp>.png and depth/<stamp>.png\n'
                '# timestamp\n' + ''.join(f'{t}\n' for t in found))
    print(f'{len(found)} of {len(stamps)} pictures are set aside, in {run / "heldout.txt"}')


if __name__ == '__main__':
    main()
