#!/usr/bin/env bash
# One patrol of config/run_list.yaml, from start to end: the robot drives the run's own route with Nav2, steers by its
# own idea of where it is (AMCL), everything is recorded, and the recording goes to the external drive.
# Usage: ./scripts/patrol.sh <run name> [other name for the recording]
#   QUALITY=low in front      only for checks; default high
#   ROUTE=short_route         a list in worlds/pump_room.yaml instead of the run's own route; only for checks
#   RECORDINGS=<folder>       packs to another folder than the external drive
#   NIGHT=1                   marks the containers, so that night.sh finds the ones it started
# Exit codes, for scripts that run many patrols:
#   0  recorded, checked and packed
#   2  the robot did not arrive
#   3  pictures are missing, or a picture without the robot's own place
#   4  the room, the lists or the map are not the frozen ones, the route is not free, or a healthy run has a fault
#   5  a disk is full or gone, or packing failed
#   1  anything else, such as an unknown run name; other codes come from Docker
# After 2 to 5 what was recorded stays in ws/data/<name>/. Everything it started is stopped, also after Ctrl-C.
set -euo pipefail
cd "$(dirname "$0")/.."
run=${1:?Usage: ./scripts/patrol.sh <run name> [other name for the recording]}
name=${2:-$run}
quality=${QUALITY:-high}
store=${RECORDINGS:-/run/media/$(id -un)/mm/patrol-twin/recordings}
out=ws/data/$name
LAPTOP_GB=8 STORE_GB=3  # a run is about 3.5 GB as pictures, and 2 GB packed; both are on the laptop for a moment
[ "$run" != map ] || LAPTOP_GB=12 STORE_GB=5  # two laps
began=$(date +%s)
stop() { echo "FAIL  $2" >&2; exit "$1"; }
python_in_image() { docker run --rm ${NIGHT:+--label patrol-night} -u "$(id -u):$(id -g)" -v "$PWD:/work" -w /work ros2_car:jazzy python3 "$@"; }
free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }

[[ $name =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ]] || stop 1 "'$name' is not a good name: use letters, digits, _ . and -."
[ ! -e "$out" ] || stop 1 "$out is there already."
sha256sum -c --quiet config/room.sha256 || stop 4 "The room, the lists or the map are not the frozen ones."
[ -d "$store" ] && [ -w "$store" ] || stop 5 "$store is not there or read-only. Is the external drive connected?"
[ ! -e "$store/$name.tar" ] || stop 1 "$store/$name.tar is there already."
[ "$(free_gb ws)" -ge $LAPTOP_GB ] || stop 5 "Less than $LAPTOP_GB GB free on the laptop."
[ "$(free_gb "$store")" -ge $STORE_GB ] || stop 5 "Less than $STORE_GB GB free in $store."
nvidia-smi -L >/dev/null || stop 1 "No Nvidia card found."
python_in_image scripts/make_run.py --name "$run" >/dev/null || stop 1 "No run file for $run."
echo "Run $run, recorded as $name, quality $quality"
source scripts/gpu_memory.sh

# In the background, so that a stop signal gets through to the container at once.
./run.sh bash -c '
  trap "exit 1" TERM INT
  source /opt/ros/jazzy/setup.bash
  cd ~/ws && colcon build --symlink-install --base-paths src >/tmp/build.log 2>&1 || { tail -20 /tmp/build.log; exit 1; }
  source install/setup.bash
  run=$HOME/ws/data/runs/$1.yaml out=$HOME/ws/data/$2 quality=$3 route=$4
  bin=install/ros2_car_bringup/lib/ros2_car_bringup
  $bin/check_route.py $run >/tmp/route.log || { cat /tmp/route.log; exit 4; }
  tail -1 /tmp/route.log
  mkdir $out && cp $run $out/run.yaml
  fps=$(python3 -c "
import os, sys, yaml
mode = yaml.safe_load(open(os.path.expanduser(\"~/config/quality.yaml\")))[sys.argv[1]]
print(mode.get(\"record_fps\", mode[\"fps\"]))" $quality)
  ros2 launch ros2_car_bringup nav.launch.py gui:=false rviz:=false quality:=$quality fps:=$fps run:=$run world_out:=/tmp/world \
    >$out/simulation.log 2>&1 &
  # Started directly, not with "ros2 run", so the stop signal reaches the recorder itself.
  $bin/record_drive.py --ros-args -p out:=$out -p own_place:=true >$out/recorder.log 2>&1 &
  recorder=$!
  while [ -z "$(ls $out/rgb 2>/dev/null)" ] && kill -0 $recorder 2>/dev/null; do sleep 0.5; done
  # In one move: the check outside waits for this file.
  cp /tmp/world/pump_room.sdf $out/.world.sdf && mv $out/.world.sdf $out/world.sdf
  $bin/patrol_route.py --ros-args -p run:=$run ${route:+-p route:=$route} >$out/drive.log 2>&1 &
  drive=$! arrived=0
  # Ends when the drive ends, or at once when the recorder gives up.
  wait -n $drive $recorder || true
  if kill -0 $recorder 2>/dev/null; then
    wait $drive || arrived=$?
    kill -INT $recorder
  fi
  recorded=0; wait $recorder || recorded=$?
  cat $out/recorder.log; grep -v "^\[INFO\].*Spinning" $out/drive.log
  [ $arrived = 0 ] || { echo "FAIL  the robot did not arrive, see drive.log and simulation.log"; exit 2; }
  [ $recorded = 0 ] || { echo "FAIL  the recording is not complete, see recorder.log and simulation.log"; exit 3; }
' _ "$run" "$name" "$quality" "${ROUTE:-}" &
container=$!
trap 'kill -TERM $container 2>/dev/null; wait $container; echo "Stopped." >&2; exit 1' INT TERM HUP
# Healthy or not says the frozen list, never the run file. The check takes the world that Gazebo got, in the first
# seconds of the recording: a healthy run with a fault in it is stopped there.
if ! grep -q "name: $run,.*faults:" config/run_list.yaml; then
  while [ ! -f "$out/world.sdf" ] && kill -0 $container 2>/dev/null; do sleep 1; done
  if [ -f "$out/world.sdf" ] && ! python_in_image scripts/check_healthy.py "$out"; then
    kill -TERM $container 2>/dev/null || true
    wait $container || true
    stop 4 "$name is not a healthy run."
  fi
fi
status=0
wait $container || status=$?
print_gpu_peak
[ $status = 0 ] || exit $status

if [ "$run" = map ]; then
  python_in_image scripts/set_aside.py "$out" || stop 1 "No list of the pictures that are set aside."
fi
# What cannot be found again later. dirty: files of the repo were changed after that commit.
cat >"$out/patrol.yaml" <<END
run: $run
commit: $(git rev-parse HEAD)
dirty: $([ -z "$(git status --porcelain)" ] && echo false || echo true)
room_checksum: $(sha256sum <config/room.sha256 | cut -d' ' -f1)
peak_gpu_mb: $(sort -n "$samples" | tail -1)
real_seconds_per_recorded_second: $(sed -n 's/.*: \([0-9.]*\) per recorded second$/\1/p' "$out/recorder.log")
started: $(date -d "@$began" +%Y-%m-%dT%H:%M:%S%:z)
real_seconds_before_packing: $(($(date +%s) - began))
END
RECORDINGS=$store ./scripts/pack_run.sh "$name" || stop 5 "Packing failed."
echo "Done in $((($(date +%s) - began + 30) / 60)) minutes: $run is on the drive as $name.tar"
