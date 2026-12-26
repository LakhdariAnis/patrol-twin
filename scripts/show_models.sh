#!/usr/bin/env bash
# Puts all models in the test room in high quality, without a window: pictures with their names from
# the robot's camera, then a 5 s recording for the time per recorded second. Prints the GPU memory.
# Usage: ./scripts/show_models.sh [shots]     shots = only the pictures
# The pictures land in ws/data/models/. The recording is deleted after counting.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f ws/install/setup.bash ] || { echo "Build first: ./run.sh colcon build --symlink-install --base-paths src" >&2; exit 1; }
source scripts/gpu_memory.sh

status=0
./run.sh bash -c '
  source /opt/ros/jazzy/setup.bash && source ~/ws/install/setup.bash
  out=$HOME/ws/data/models
  bin=~/ws/install/ros2_car_bringup/lib/ros2_car_bringup
  share=~/ws/install/ros2_car_description/share/ros2_car_description
  world=$share/worlds/show_models_run.sdf
  trap "rm -rf $world $out/recording" EXIT
  $bin/show_models.py world $share/models $share/worlds/test_look.sdf $world || exit 1
  rm -rf $out && mkdir -p $out
  ros2 launch ros2_car_bringup sim.launch.py gui:=false quality:=high world:=show_models_run x:=1.8 y:=3.0 >$out/sim.log 2>&1 &
  $bin/show_models.py shots $share/models show_models_run $out || { tail -20 $out/sim.log; exit 1; }
  if [ "$1" != shots ]; then
    $bin/look_test.py turn &
    $bin/record_drive.py --ros-args -p out:=$out/recording -p seconds:=5.0 || exit 1
  fi
  grep -iE "\[Err\]|error|exceeds|unable" $out/sim.log | sort | uniq -c | head -15
' _ "${1:-}" || status=$?
print_gpu_peak
exit $status
