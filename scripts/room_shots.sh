#!/usr/bin/env bash
# Takes pictures of the pump room with the robot's camera in high quality, without a window.
# Usage: ./scripts/room_shots.sh <name> <spot>:<x>,<y>,<yaw> ...
#   x, y in the world (m), yaw in degrees (0 = east, 90 = north). At least one spot.
#   Example: ./scripts/room_shots.sh corner1 photo:2.9,5.4,150
#   RUN=<file> in front uses a run file of make_run.py: RUN=ws/data/runs/test_7.yaml ./scripts/room_shots.sh ...
#   FIXED=1 in front: the robot hangs 1 mm above the floor, so two starts give pictures from exactly the same place.
#   Also 10 instead of 30 camera pictures per second: about 3 times faster per spot.
# The pictures land in ws/data/room/<name>/. Prints the peak GPU memory.
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?Usage: ./scripts/room_shots.sh <name> <spot>:<x>,<y>,<yaw> ...}
shift
[ $# -gt 0 ] || { echo "Give at least one spot, for example photo:2.9,5.4,150" >&2; exit 1; }
[ -z "${RUN:-}" ] || { [[ $RUN == ws/* ]] && [ -f "$RUN" ]; } || { echo "RUN must be a file in ws/, seen from here: $RUN" >&2; exit 1; }
[ -f ws/install/setup.bash ] || { echo "Build first: ./run.sh colcon build --symlink-install --base-paths src" >&2; exit 1; }
source scripts/gpu_memory.sh

status=0
./run.sh env FIXED="${FIXED:-}" bash -c '
  source /opt/ros/jazzy/setup.bash && source ~/ws/install/setup.bash
  run=${2:+run:=$HOME/$2} out=$HOME/ws/data/room/$1; shift 2
  mkdir -p $out
  ros2 launch ros2_car_bringup sim.launch.py gui:=false quality:=high ${FIXED:+gravity:=false fps:=10} $run >$out/sim.log 2>&1 &
  ~/ws/install/ros2_car_bringup/lib/ros2_car_bringup/look_test.py shots pump_room $out "$@" || { tail -20 $out/sim.log; exit 1; }
  grep -iE "\[Err\]|error|exceeds|unable" $out/sim.log | sort | uniq -c | head -15 || true
' _ "$name" "${RUN:-}" "$@" || status=$?
print_gpu_peak
exit $status
