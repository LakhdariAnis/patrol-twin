#!/usr/bin/env bash
# Measures how fast the simulation runs without a window, with camera, depth and lidar
# being read. Prints the average real-time factor and the peak GPU memory.
# Close other programs first: a busy laptop spoils the number.
# Usage: ./scripts/measure_speed.sh [seconds] [low|high]   default: 60 low
set -euo pipefail
cd "$(dirname "$0")/.."
seconds=${1:-60}
quality=${2:-low}
[ -f ws/install/setup.bash ] || { echo "Build first: ./run.sh colcon build --symlink-install --base-paths src" >&2; exit 1; }
nvidia-smi -L >/dev/null || { echo "No Nvidia card found, so GPU memory cannot be measured." >&2; exit 1; }

source scripts/gpu_memory.sh
echo "Quality: $quality"

status=0
./run.sh bash -c '
  source /opt/ros/jazzy/setup.bash && source ~/ws/install/setup.bash
  ros2 launch ros2_car_bringup sim.launch.py gui:=false quality:='"$quality"' >/tmp/sim.log 2>&1 &
  ros2 run ros2_car_bringup measure_speed.py '"$seconds"' || { tail -20 /tmp/sim.log; exit 1; }
' || status=$?

print_gpu_peak
exit $status
