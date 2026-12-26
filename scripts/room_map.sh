#!/usr/bin/env bash
# Drives the patrol route without a window, in low mode, to draw the map of the room or to test it.
# Usage: ./scripts/room_map.sh make <map>            draws maps/<map>.pgm and .yaml with slam_toolbox
#        ./scripts/room_map.sh check <name> [map]    drives with AMCL on the saved map; default map pump_room
#   RUN=<file> in front uses a run file of make_run.py: its room, its route and its speed.
# Both compare the robot's own place with Gazebo's true one (check_position.py), in ws/data/room_map/<name>/.
# drive_route.py steers by the true position, so that every drive follows the same route.
# The map and AMCL never get it.
set -euo pipefail
cd "$(dirname "$0")/.."
usage="Usage: ./scripts/room_map.sh make <map> | check <name> [map]"
what=${1:?$usage} name=${2:?$usage} map=${3:-pump_room}
case $what in
  make) map=$name launch=mapping
    [ ! -e "maps/$map.yaml" ] || { echo "maps/$map.yaml is there already. Every run must use the same map: delete it yourself to make a new one." >&2; exit 1; } ;;
  check) launch=localization
    [ -f "maps/$map.yaml" ] || { echo "No maps/$map.yaml. Make it first: ./scripts/room_map.sh make $map" >&2; exit 1; } ;;
  *) echo "$usage" >&2; exit 1 ;;
esac
[ -z "${RUN:-}" ] || { [[ $RUN == ws/* ]] && [ -f "$RUN" ]; } || { echo "RUN must be a file in ws/, seen from here: $RUN" >&2; exit 1; }
sha256sum -c --quiet config/room.sha256 || { echo "The room is not the frozen one." >&2; exit 1; }
source scripts/gpu_memory.sh

status=0
./run.sh bash -c '
  source /opt/ros/jazzy/setup.bash
  cd ~/ws && colcon build --symlink-install --base-paths src --packages-select ros2_car_bringup >/tmp/build.log 2>&1 || { tail -20 /tmp/build.log; exit 1; }
  source ~/ws/install/setup.bash
  what=$1 out=$HOME/ws/data/room_map/$2 map=$3 launch=$4 run=${5:+$HOME/$5}
  mkdir -p $out
  ros2 launch ros2_car_bringup $launch.launch.py gui:=false rviz:=false map:=$map ${run:+run:=$run} >$out/sim.log 2>&1 &
  ~/ws/install/ros2_car_bringup/lib/ros2_car_bringup/check_position.py $out &
  check=$!
  # Drive off only when there is a map. AMCL gets it only once, at the start: transient_local asks for that old message.
  timeout 120 bash -c "until timeout 15 ros2 topic echo --once --qos-durability transient_local --qos-reliability reliable \
    /map --field info >/dev/null 2>&1; do sleep 1; done" \
    || { echo "FAIL  no map after 120 s"; tail -20 $out/sim.log; exit 1; }
  sleep 5
  timeout 1500 ros2 run ros2_car_bringup drive_route.py --ros-args ${run:+-p run:=$run} >$out/drive.log 2>&1 \
    || { echo "FAIL  the drive did not end"; tail -5 $out/drive.log; exit 1; }
  sleep 3
  if [ $what = make ]; then
    # No use_sim_time: a new program has no /clock yet, and its waiting time would never end.
    ros2 run nav2_map_server map_saver_cli -f ~/maps/$map --ros-args -p save_map_timeout:=10.0 >$out/save.log 2>&1 \
      || { tail -5 $out/save.log; exit 1; }
  fi
  kill -INT $check; wait $check
' _ "$what" "$name" "$map" "$launch" "${RUN:-}" || status=$?
print_gpu_peak
exit $status
