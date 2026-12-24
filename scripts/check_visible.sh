#!/usr/bin/env bash
# Proves that the camera sees every fault from the route of its own run. The rules are in check_visible.py.
# Usage: ./scripts/check_visible.sh [run ...]   default: all runs with faults, and the hidden toolbox (about 25 minutes)
#   Example: ./scripts/check_visible.sh test_tool_2      takes the pictures of one run again, then prints the whole table
#   ./scripts/check_visible.sh table                     only the table and the page
# One start of Gazebo for the healthy world and one for the fault world of each run; one at a time, because each needs
# 3.2 GB of GPU memory. Pictures: ws/data/room/s210_*/ (about 6 GB), the page: ws/data/room/s210_all_faults.jpg.
set -euo pipefail
cd "$(dirname "$0")/.."
check() { docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/check_visible.py "$@"; }

runs=("$@")
[ $# -gt 0 ] || runs=(test_{missing,tool,puddle}_{1,2,3} tune_faults hidden)
[ "${runs[0]}" = table ] && runs=()
measuring=
for run in "${runs[@]}"; do
  spots=$(check spots "$run")
  for world in "${run}_healthy" "$run"; do
    # shellcheck disable=SC2086  # one argument per place
    RUN=ws/data/runs/s210_$world.yaml FIXED=1 ./scripts/room_shots.sh "s210_$world" $spots | grep -v "average brightness"
  done
  echo "$spots" >"ws/data/room/s210_$run/spots.txt"
  [ -z "$measuring" ] || wait "$measuring"
  check measure "$run" &  # while Gazebo takes the pictures of the next run
  measuring=$!
done
[ -z "$measuring" ] || wait "$measuring"
check table
