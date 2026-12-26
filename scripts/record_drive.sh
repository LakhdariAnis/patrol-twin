#!/usr/bin/env bash
# Records a scripted drive without a window: every colour and depth picture, the true path and
# the path the robot thinks it drove. Prints the picture count, the time and the peak GPU memory.
# Usage: ./scripts/record_drive.sh <name> [low|high] [seconds] [route] [fps]
#   name     new folder in ws/data/
#   seconds  simulated seconds to record; default 0 = until the route is done
#   route    a list in worlds/pump_room.yaml; default short_route, or with RUN the run's own patrol route
#   fps      pictures per simulated second; default record_fps of the mode in config/quality.yaml.
#            30 is for smooth videos.
#   RUN=<file> in front uses a run file of make_run.py; it is saved with the recording as run.yaml
#   and gives the speed too:
#   RUN=ws/data/runs/test_7.yaml ./scripts/record_drive.sh test7 high
# The finished world is saved as world.sdf. When the run file has no faults, scripts/check_healthy.py
# must find none in that world, or this script ends with an error.
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?Usage: ./scripts/record_drive.sh <name> [low|high] [seconds] [route] [fps]}
quality=${2:-low}
seconds=${3:-0}
route=${4:-}
[ -n "$route${RUN:-}" ] || route=short_route
fps=${5:-}
# The room is frozen: every recording must show the same one.
sha256sum -c --quiet config/room.sha256 || { echo "The room, or the list of faults or runs, is not the frozen one, so nothing is recorded." >&2; exit 1; }
[ -z "${RUN:-}" ] || { [[ $RUN == ws/* ]] && [ -f "$RUN" ]; } || { echo "RUN must be a file in ws/, seen from here: $RUN" >&2; exit 1; }
[ -f ws/install/setup.bash ] || { echo "Build first: ./run.sh colcon build --symlink-install --base-paths src" >&2; exit 1; }
nvidia-smi -L >/dev/null || { echo "No Nvidia card found, so GPU memory cannot be measured." >&2; exit 1; }
source scripts/gpu_memory.sh
echo "Quality: $quality"

status=0
./run.sh bash -c '
  source /opt/ros/jazzy/setup.bash && source ~/ws/install/setup.bash
  name=$1 quality=$2 seconds=$3 route=$4 fps=$5 run=${6:+$HOME/$6}
  [ -n "$fps" ] || fps=$(python3 -c "
import os, sys, yaml
mode = yaml.safe_load(open(os.path.expanduser(\"~/config/quality.yaml\")))[sys.argv[1]]
print(mode.get(\"record_fps\", mode[\"fps\"]))" "$quality")
  ros2 launch ros2_car_bringup sim.launch.py gui:=false quality:=$quality fps:=$fps world_out:=/tmp/world ${run:+run:=$run} >/tmp/sim.log 2>&1 &
  # Started directly, not with "ros2 run", so the stop signal reaches the recorder itself.
  ~/ws/install/ros2_car_bringup/lib/ros2_car_bringup/record_drive.py --ros-args \
    -p out:=$HOME/ws/data/$name -p seconds:=$(printf %.1f $seconds) &
  recorder=$!
  # A whole route: drive off only when the recording has started. A few seconds: drive at
  # once, so the robot moves in all of them.
  while [ $seconds = 0 ] && [ -z "$(ls ~/ws/data/$name/rgb 2>/dev/null)" ] && kill -0 $recorder 2>/dev/null; do sleep 0.5; done
  ros2 run ros2_car_bringup drive_route.py --ros-args ${route:+-p route:=$route} ${run:+-p run:=$run} >/tmp/drive.log 2>&1 &
  drive=$!
  # Ends when the drive is done, or at once when the recorder gives up.
  if [ $seconds = 0 ]; then wait -n $drive $recorder || true; kill -INT $recorder 2>/dev/null || true; fi
  wait $recorder || { tail -20 /tmp/sim.log; exit 1; }
  cp /tmp/world/pump_room.sdf ~/ws/data/$name/world.sdf
  if [ -n "$run" ]; then cp "$run" ~/ws/data/$name/run.yaml; fi
' _ "$name" "$quality" "$seconds" "$route" "$fps" "${RUN:-}" || status=$?
print_gpu_peak
if [ $status = 0 ] && [ -n "${RUN:-}" ] && ! grep -q '^faults:' "$RUN"; then
  docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/work:ro" -w /work ros2_car:jazzy \
    python3 scripts/check_healthy.py "ws/data/$name" || status=$?
fi
exit $status
