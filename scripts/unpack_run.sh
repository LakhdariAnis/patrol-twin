#!/usr/bin/env bash
# Brings a recording back from the external drive to ws/data/<name>/, the same folder with PNG
# pictures as before scripts/pack_run.sh. The tar stays on the drive.
# Adds the camera noise that run.yaml asks for, the same noise every time:
#   seed: 12
#   noise: {colour: 2.0, depth: 0.005}   # standard deviation: of 255, and as a share of the distance
# Usage: ./scripts/unpack_run.sh <name> [--clean] [--every <n>]
#   --clean       without noise
#   --every <n>   only every n-th picture, when the laptop has no room for all
# RECORDINGS=<folder> reads from another folder.
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?Usage: ./scripts/unpack_run.sh <name> [--clean] [--every <n>]}
options=("${@:2}")
store=${RECORDINGS:-/run/media/$(id -un)/mm/patrol-twin/recordings}
run=ws/data/$name
stop() { echo "$*" >&2; exit 1; }

[[ $name =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ]] || stop "'$name' is not a good run name: use letters, digits, _ . and -."
[[ "${options[*]}" =~ ^(--clean)?\ ?(--every\ [1-9][0-9]*)?$ ]] || stop "Unknown options: ${options[*]}. Only --clean and then --every <n> exist."
[ -d "$store" ] || stop "$store is not there. Is the external drive connected?"
[ -f "$store/$name.tar.sha256" ] || stop "$store/$name.tar.sha256 is missing: no complete run of pack_run.sh."
[ ! -e "$run" ] || stop "$run exists already."

work=$(mktemp -d ws/data/.unpack_XXXXXX)
trap 'rm -rf "${work:?}"' EXIT

SECONDS=0
mkfifo "$work/pipe"
sha256sum <"$work/pipe" >"$work/read" &
tee "$work/pipe" <"$store/$name.tar" | tar -xf - -C "$work" || stop "$store/$name.tar cannot be read."
wait $!
[ "$(cut -d' ' -f1 "$work/read")" = "$(cut -d' ' -f1 "$store/$name.tar.sha256")" ] \
  || stop "$store/$name.tar is damaged: its checksum is wrong."
echo "Read from the drive: $SECONDS s"

SECONDS=0
# The video stays outside the run folder, so it is gone when the work folder is.
mv "$work/$name/colour.mkv" "$work/colour.mkv"
ffmpeg -v error -i "$work/colour.mkv" -f rawvideo -pix_fmt rgb24 - \
  | docker run --rm ${NIGHT:+--label patrol-night} -i --network none --entrypoint= -u "$(id -u):$(id -g)" -v "$PWD/scripts:/scripts:ro" \
      -v "$PWD/$work:/run_folder" ros2_car:jazzy python3 /scripts/run_pictures.py write "/run_folder/$name" "${options[@]}" \
  || stop "Making the pictures failed."
echo "Pictures made: $SECONDS s"
mv -T "$work/$name" "$run"
echo "Unpacked: $run"
