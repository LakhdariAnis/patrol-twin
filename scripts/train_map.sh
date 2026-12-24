#!/usr/bin/env bash
# Trains the full 3D map of the pump room from the map run on the external drive, and scores it on the pictures that
# were set aside. The map lands in the folder `out` of config/map.yaml, with stats.json (training) and score.json.
# Usage: ./scripts/train_map.sh [options of gs/train.py, to try something: --iters 300 --out ws/data/map_try]
# The unpacked pictures (2.6 GB) are deleted at the end; the run stays on the drive. A finished map stays as it is.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(sed -n 's/^out: *\([^ ]*\).*/\1/p' config/map.yaml)
for ((i = 1; i < $#; i++)); do [ "${!i}" != --out ] || { next=$((i + 1)); out=${!next}; }; done

[ ! -f "$out/score.json" ] || { echo "$out is finished already."; exit 0; }
# .by_train_map marks the pictures that this script unpacked. Another ws/data/map is never deleted.
[ ! -e ws/data/map/.by_train_map ] || rm -rf ws/data/map
[ ! -e ws/data/map ] || { echo "FAIL  ws/data/map is there already. Move it away first." >&2; exit 1; }
./scripts/unpack_run.sh map --every 4
touch ws/data/map/.by_train_map
source scripts/gpu_memory.sh
# train.py writes stats.json last, so with it the training is done and only the score is missing.
[ -f "$out/stats.json" ] || gs/run.sh python3 gs/train.py --config config/map.yaml "$@"
gs/run.sh python3 gs/score_map.py --run ws/data/map --map "$out"
print_gpu_peak
rm -rf ws/data/map
