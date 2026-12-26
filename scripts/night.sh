#!/usr/bin/env bash
# The night batch: trains the 3D map, then records every run of config/run_list.yaml, one after another, alone.
# Usage: ./scripts/night.sh            all that is not finished yet
#        ./scripts/night.sh --check    starts nothing: is all ready, what is left, how long will it take
#        ./scripts/night.sh <run> ...  only these runs, without the 3D map
# Stop: Ctrl-C. Start again: the same command; what is finished is skipped.
# A run that fails or hangs does not stop the night: its files go to failed/ next to the recordings, the reason to
# ws/data/night/night.log, and it gets one second try, with the same seed, after all others.
# The night stops between two runs when a disk is nearly full, the drive is gone or the charger is unplugged.
# ws/data/night/status.md is written after each run, its table goes on after a new start; the full output of each try is in ws/data/night/logs/.
# QUALITY, ROUTE and RECORDINGS as in patrol.sh, only for trials. LIMIT=<minutes> is the time limit of a run.
# Ends with 0 when all is finished, 1 when something is left.
set -uo pipefail
cd "$(dirname "$0")/.."
LAPTOP_GB=15 STORE_GB=10          # free before each run, in billions of bytes
RUN_MIN=13 RUN_LIMIT=${LIMIT:-26} # measured in step 212: 11 and 13 minutes; the limit is twice that
MAP_MIN=18 MAP_LIMIT=${LIMIT:-36} # the map run has two laps, measured in step 213
TRAIN_MIN=75 TRAIN_LIMIT=180      # expected 60 to 90 minutes, not measured
store=${RECORDINGS:-/run/media/$(id -un)/mm/patrol-twin/recordings}
night=ws/data/night
status=$night/status.md
trained=$(sed -n 's/^out: *\([^ ]*\).*/\1/p' config/map.yaml)/score.json

check=false; [ "${1:-}" != --check ] || { check=true; shift; }
mapfile -t list < <(sed -n 's/^- {name: \([a-z0-9_]*\),.*/\1/p' config/run_list.yaml)
for name in "$@"; do
  [[ " ${list[*]} " == *" $name "* ]] || { echo "$name is not a run of config/run_list.yaml." >&2; exit 1; }
done
if [ $# -gt 0 ]; then
  mapfile -t jobs < <(for name in "${list[@]}"; do [[ " $* " != *" $name "* ]] || echo "$name"; done)
else
  jobs=("${list[0]}" train_map "${list[@]:1}")  # the map run comes first: the training needs it
fi
mkdir -p $night/logs

# No sleep, also with a closed lid, as long as this script runs.
if ! $check && [ -z "${NIGHT:-}" ]; then
  export NIGHT=1
  exec systemd-inhibit --what=idle:sleep:handle-lid-switch --who=patrol-twin --why="The night batch records" ./scripts/night.sh "$@"
fi

free_gb() { local n; n=$(df -B1 --output=avail "$1" 2>/dev/null | tail -1); echo $((${n:-0} / 1000000000)); }
say() { echo "$(date '+%F %H:%M:%S')  $*" | tee -a $night/night.log; }
complete() { if [ "$1" = train_map ]; then [ -f "$trained" ]; else [ -f "$store/$1.tar" ] && [ -f "$store/$1.tar.sha256" ]; fi; }
minutes_of() {  # of all these jobs together
  local sum=0 name
  for name in "$@"; do case $name in map) sum=$((sum + MAP_MIN)) ;; train_map) sum=$((sum + TRAIN_MIN)) ;; *) sum=$((sum + RUN_MIN)) ;; esac; done
  echo $sum
}

# btrfs gives the room of deleted files back only some seconds later, so "full" counts after 40 s.
has_room() {
  local i
  for i in {1..8}; do
    [ "$(free_gb "$1")" -lt "$2" ] || return 0
    sync -f "$1"; sleep 5
  done
  return 1
}
# Prints why the next run cannot start; nothing when it can.
not_ready() {
  if [ ! -d "$store" ] || [ ! -w "$store" ]; then echo "The drive is gone or read-only: $store."
  elif ! has_room "$store" $STORE_GB; then echo "The drive is nearly full: $(free_gb "$store") GB free, $STORE_GB needed."; fi
  has_room ws $LAPTOP_GB || echo "The laptop is nearly full: $(free_gb ws) GB free, $LAPTOP_GB needed."
  grep -qs 1 /sys/class/power_supply/A*/online || echo "The laptop is not on its charger."
}
# Only before the first run.
not_alone() {
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) || { echo "No Nvidia card found."; return; }
  [ "$used" -lt 200 ] || echo "Another program uses the graphics card ($used MB): $(nvidia-smi pmon -c 1 -s m | awk '!/^#/ && $2 != "-" {printf "%s ", $NF}')"
  [ -z "$(docker ps -q --filter label=patrol-night)" ] || echo "A night runs already, or a container of an earlier one."
}

rows='' current='' left=() failed=() skipped=0
write_status() {
  local todo=($current "${left[@]}" "${failed[@]}") finished=0 name
  for name in "${jobs[@]}"; do if complete "$name"; then finished=$((finished + 1)); fi; done
  {
    printf '# Night batch\n\n%s\n\n' "$1"
    echo "- Finished: $finished of ${#jobs[@]}$([ $skipped = 0 ] || echo " ($skipped of them before this start)")"
    [ ${#todo[@]} = 0 ] || echo "- Left: ${#todo[@]}, ready at about $(date -d "+$(minutes_of "${todo[@]}") minutes" '+%a %H:%M')"
    echo "- Free: laptop $(free_gb ws) GB, drive $(free_gb "$store") GB"
    echo "- Written: $(date '+%F %H:%M')"
    printf '\n| Run | Result | Minutes | Pictures | GPU memory | Laptop free | Drive free |\n|---|---|---|---|---|---|---|\n%s' "$rows"
  } >$status.new && mv $status.new $status
}

# What a try leaves behind: containers that did not stop, and half-made files.
clean_up() {
  local name=$1 kept ids
  ids=$(docker ps -q --filter label=patrol-night)
  [ -z "$ids" ] || { docker kill $ids >/dev/null; say "      containers stopped by force: $(wc -w <<<"$ids")"; }
  rm -rf ws/data/.pack_?????? ws/data/.unpack_??????
  if [ "$name" = train_map ]; then
    [ ! -e ws/data/map/.by_train_map ] || rm -rf ws/data/map
    return
  fi
  rm -f "${store:?}/${name:?}.tar.part"
  kept=${name}_$stamp
  # A tar without its checksum file is not complete.
  if [ -e "$store/$name.tar" ] && ! complete "$name"; then
    mkdir -p "$store/failed" && mv "$store/$name.tar" "$store/failed/${kept}_half.tar"
  fi
  [ -e "ws/data/$name" ] || return
  mkdir -p ws/data/failed && mv "ws/data/$name" "ws/data/failed/$kept" || return
  # To the drive, because the laptop has no room for several of them.
  if [ -d "$store" ] && mkdir -p "$store/failed" \
    && tar -cf "$store/failed/$kept.tar" -C ws/data/failed "$kept" && sync "$store/failed/$kept.tar"; then
    rm -rf "ws/data/failed/${kept:?}"
    say "      its files: $store/failed/$kept.tar"
  else
    say "      its files: ws/data/failed/$kept"
  fi
}

why() {  # of an exit code
  case $1 in
    2) echo "the robot did not arrive" ;;
    3) echo "pictures are missing" ;;
    4) if grep -q 'not a healthy run' "$log"; then echo "a healthy run with a fault in it"; else echo "room, lists, map or route are not right"; fi ;;
    5) echo "disk full or gone, or packing failed" ;;
    124 | 137) echo "hung, stopped after $limit minutes" ;;
    0) echo "no finished file" ;;
    *) echo "error $1" ;;
  esac
}

job=''
stopped() {
  trap '' INT TERM HUP
  say "Stopped by you, this takes up to a minute."
  if [ -n "$job" ]; then kill -TERM "$job" 2>/dev/null; wait "$job"; fi
  [ -z "$current" ] || clean_up "$current"
  write_status "**Stopped by you** at $(date +%H:%M). Start again with the same command."
  exit 1
}

try() {  # one run; false when it failed
  local began=$SECONDS code result pictures gpu again=$2
  current=$1 stamp=$(date +%m%d_%H%M%S)
  log=$night/logs/${current}_$stamp.log
  say "$current starts$again"
  clean_up "$current"  # left by a night that was cut off
  write_status "**Running:** $current$again, since $(date +%H:%M)"
  case $current in
    train_map) limit=$TRAIN_LIMIT command=(./scripts/train_map.sh) ;;
    map) limit=$MAP_LIMIT command=(./scripts/patrol.sh map) ;;
    *) limit=$RUN_LIMIT command=(./scripts/patrol.sh "$current") ;;
  esac
  # timeout stops the whole group of processes. In the background, so that Ctrl-C is seen at once.
  timeout -k 60 "${limit}m" "${command[@]}" >"$log" 2>&1 </dev/null 9>&- &
  job=$!
  wait $job; code=$?
  job=''
  clean_up "$current"
  if [ $code = 0 ] && complete "$current"; then result=good; else result="**failed:** $(why $code)"; fi
  pictures=$(sed -n 's/^\([0-9]*\) complete moments.*/\1/p; s/^\([0-9]*\) train frames.*/\1/p' "$log" | tail -1)
  gpu=$(sed -n 's/^Peak GPU memory: \([0-9]*\) MB.*/\1 MB/p' "$log" | tail -1)
  rows+="| $current$again | $result | $(((SECONDS - began + 30) / 60)) | ${pictures:--} | ${gpu:--} | $(free_gb ws) GB | $(free_gb "$store") GB |"$'\n'
  say "$current: $result"
  [ "$result" = good ] || { grep -m3 '^FAIL' "$log" | sed 's/^/      /' | tee -a $night/night.log; say "      see $log"; }
  current=''
  [ "$result" = good ]
}

for name in "${jobs[@]}"; do if complete "$name"; then skipped=$((skipped + 1)); else left+=("$name"); fi; done
problems=$(not_ready; not_alone)
echo "The frozen room, and the route, values and faults of all runs:"
sha256sum -c --quiet config/room.sha256 && echo "ok    the room, the lists and the map are the frozen ones" || problems+=$'\nThe room is not the frozen one.'
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/make_run_list.py --check \
  || problems+=$'\nThe list of runs is not good.'
minutes=$(minutes_of "${left[@]}")
echo "Finished: $skipped of ${#jobs[@]}. Left (${#left[@]}): ${left[*]:-nothing}"
echo "Expected: $((minutes / 60)) h $((minutes % 60)) min, until about $(date -d "+$minutes minutes" '+%a %H:%M') when it starts now."
echo "Free: laptop $(free_gb ws) GB, drive $(free_gb "$store") GB"
memory=$(awk '/MemAvailable/ {print int($2 / 1000000)}' /proc/meminfo)
if [[ " ${left[*]} " == *" train_map "* ]] && [ "$memory" -lt 8 ]; then
  echo "Careful: only $memory GB of memory is free and the 3D map needs 7. Close the browser."
fi
if [ -n "$problems" ]; then printf 'NOT READY:\n%s\n' "$problems" >&2; exit 1; fi
if $check; then echo "READY"; exit 0; fi

exec 9>$night/.lock
flock -n 9 || { echo "A night runs already." >&2; exit 1; }
trap stopped INT TERM HUP
# The table goes on after a new start.
rows=$(sed '1,/^|---/d' $status 2>/dev/null); rows=${rows:+$rows$'\n'}
say "Night starts: ${#left[@]} left, $skipped finished before"

end=''
for again in '' ' (second try)'; do
  if [ -n "$again" ]; then left=("${failed[@]}") failed=(); fi
  while [ ${#left[@]} -gt 0 ]; do
    end=$(not_ready)
    [ -z "$end" ] || break 2
    next=${left[0]}
    left=("${left[@]:1}")
    try "$next" "$again" || failed+=("$next")
  done
done
if [ -n "$end" ]; then
  say "Stopped before ${left[0]}: ${end//$'\n'/ }"
  write_status "**Stopped** at $(date +%H:%M), before ${left[0]}: ${end//$'\n'/ } Start again with the same command."
  exit 1
fi
if [ ${#failed[@]} -gt 0 ]; then
  say "Finished, but these failed twice: ${failed[*]}"
  write_status "**Finished** at $(date +%H:%M), but these failed twice: ${failed[*]}. The same command tries them again."
  exit 1
fi
say "All finished."
write_status "**All finished** at $(date +%H:%M)."
