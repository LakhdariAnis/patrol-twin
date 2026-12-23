#!/usr/bin/env bash
# Measures how fast the simulation runs without a window, with camera, depth and lidar
# being read. Prints the average real-time factor and the peak GPU memory.
# Close other programs first: a busy laptop spoils the number.
# Usage: ./scripts/measure_speed.sh [seconds]   default: 60
set -euo pipefail
cd "$(dirname "$0")/.."
seconds=${1:-60}
[ -f ws/install/setup.bash ] || { echo "Build first: ./run.sh colcon build --symlink-install" >&2; exit 1; }
nvidia-smi -L >/dev/null || { echo "No Nvidia card found, so GPU memory cannot be measured." >&2; exit 1; }

gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; }

before=$(gpu_used)
echo "Before the start: $before MB of GPU memory in use, laptop load $(cut -d' ' -f1 /proc/loadavg) on $(nproc) cores"
echo "Other programs on the GPU:"
nvidia-smi pmon -c 1 -s m | awk '!/^#/ && $2 != "-" {print "  " $0; n++} END {if (!n) print "  none"}'

samples=$(mktemp)
(while gpu_used; do sleep 1; done) >"$samples" 2>/dev/null &
sampler=$!
trap 'kill $sampler 2>/dev/null || true; rm -f "$samples"' EXIT

status=0
./run.sh bash -c '
  source /opt/ros/jazzy/setup.bash && source ~/ws/install/setup.bash
  ros2 launch ros2_car_bringup sim.launch.py gui:=false >/tmp/sim.log 2>&1 &
  ros2 run ros2_car_bringup measure_speed.py '"$seconds"' || { tail -20 /tmp/sim.log; exit 1; }
' || status=$?

peak=$(sort -n "$samples" | tail -1)
echo "Peak GPU memory: $peak MB in total, $((peak - before)) MB more than before the start"
exit $status
