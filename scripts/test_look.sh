#!/usr/bin/env bash
# Shows the test world in high quality with one lamp setting, without a window: pictures from the
# robot's camera, then a 10 s recording to measure the time per recorded second.
# Usage: ./scripts/test_look.sh <setting> [shots]     settings: see SETTINGS in look_test.py
#   shots   only the pictures, no recording
# The pictures land in ws/data/test_look/<setting>/. The recording is deleted after counting.
set -euo pipefail
cd "$(dirname "$0")/.."
setting=${1:?Usage: ./scripts/test_look.sh <setting> [shots]}
[ -f ws/install/setup.bash ] || { echo "Build first: ./run.sh colcon build --symlink-install" >&2; exit 1; }
source scripts/gpu_memory.sh
# The pump is only there to throw a shadow. It is a candidate, not in the repository.
mkdir -p ws/build/test_look
[ -d data/candidates/fuel/Pump ] && cp -r data/candidates/fuel/Pump ws/build/test_look/

status=0
./run.sh bash -c '
  source /opt/ros/jazzy/setup.bash && source ~/ws/install/setup.bash
  export GZ_SIM_RESOURCE_PATH=$GZ_SIM_RESOURCE_PATH:$HOME/ws/build/test_look
  setting=$1 out=$HOME/ws/data/test_look/$1
  bin=~/ws/install/ros2_car_bringup/lib/ros2_car_bringup
  worlds=~/ws/install/ros2_car_description/share/ros2_car_description/worlds
  world=$worlds/test_look_run.sdf
  trap "rm -rf $world $out/recording" EXIT
  $bin/look_test.py world $setting $worlds/test_look.sdf $world || exit 1
  rm -rf $out && mkdir -p $out
  ros2 launch ros2_car_bringup sim.launch.py gui:=false quality:=high world:=test_look_run x:=3.9 y:=1.9 yaw:=1.5708 >$out/sim.log 2>&1 &
  $bin/look_test.py shots test_look_run $out || { tail -20 $out/sim.log; exit 1; }
  if [ "$2" != shots ]; then
    $bin/look_test.py turn &
    $bin/record_drive.py --ros-args -p out:=$out/recording -p seconds:=10.0 || exit 1
  fi
  grep -iE "\[Err\]|error|exceeds" $out/sim.log | sort | uniq -c | head -15
' _ "$setting" "${2:-}" || status=$?
print_gpu_peak
exit $status
