#!/usr/bin/env bash
# Moves a recording from ws/data/<name>/ to the external drive, as one small tar file. The colour
# pictures become one lossless video; everything else goes in as it is. The local folder is deleted
# only when every pixel of the video and the checksum read back from the drive are right.
# Bring it back with scripts/unpack_run.sh. Usage: ./scripts/pack_run.sh <name>
# RECORDINGS=<folder> packs to another folder.
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?Usage: ./scripts/pack_run.sh <name>}
store=${RECORDINGS:-/run/media/$(id -un)/mm/patrol-twin/recordings}
run=ws/data/$name
stop() { echo "$* Nothing is deleted from ws/data/." >&2; exit 1; }

[[ $name =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ]] || stop "'$name' is not a good run name: use letters, digits, _ . and -."
[ -f "$run/associations.txt" ] || stop "$run/associations.txt is missing, so this is not a finished recording."
[ ! -e "$run/noise_added.txt" ] || stop "$run was unpacked with noise. Only clean pictures are stored."
[ ! -e "$run/part_of_run.txt" ] || stop "$run holds only a part of its pictures."
# The folder is never made here: without the drive it would land on the laptop.
[ -d "$store" ] || stop "$store is not there. Is the external drive connected?"
[ -w "$store" ] || stop "$store is read-only."
[ ! -e "$store/$name.tar" ] || stop "$store/$name.tar exists already."

files() { find "$run" -type f -printf '%P %s %T@\n' | sort; }
before=$(files)
for kind in 2:rgb 4:depth; do
  diff <(awk -v c="${kind%:*}" '!/^#/ && NF {print $c}' "$run/associations.txt" | sort) \
       <(cd "$run" && find "${kind#*:}" -type f | sort) >&2 \
    || stop "The ${kind#*:} pictures are not the ones in associations.txt."
done

work=$(mktemp -d ws/data/.pack_XXXXXX)
part=$store/$name.tar.part
trap 'rm -rf "${work:?}" "${part:?}"' EXIT
size() { du -sm --apparent-size "$1" | cut -f1; }
old_size=$(size "$run")

# Everything but rgb/, as hard links: no copy, and the originals stay where they are.
mkdir "$work/$name"
find "$run" -mindepth 1 -maxdepth 1 ! -name rgb -exec cp -al -t "$work/$name" {} +

SECONDS=0
awk '!/^#/ && NF {print $2}' "$run/associations.txt" | (cd "$run" && xargs cat) \
  | ffmpeg -v error -f image2pipe -framerate 10 -c:v png -i - \
      -c:v libx264rgb -qp 0 -preset veryfast "$work/$name/colour.mkv" \
  || stop "Making the video failed."
echo "Video made: $SECONDS s"

SECONDS=0
ffmpeg -v error -i "$work/$name/colour.mkv" -f rawvideo -pix_fmt rgb24 - \
  | docker run --rm ${NIGHT:+--label patrol-night} -i --network none --entrypoint= -u "$(id -u):$(id -g)" -v "$PWD:/work:ro" -w /work \
      ros2_car:jazzy python3 scripts/run_pictures.py compare "$run" \
  || stop "The video is not the same as the pictures."
echo "Pixels compared: $SECONDS s"

SECONDS=0
sent=$(tar -cf - -C "$work" "$name" | tee "$part" | sha256sum) || stop "Writing to the drive failed."
sync "$part" || stop "Writing to the drive failed."
echo "Written to the drive: $SECONDS s"

# iflag=direct reads the drive itself, not the copy that is still in memory. The same pass
# compares every file in the tar with the one on the laptop.
SECONDS=0
mkfifo "$work/pipe"
sha256sum <"$work/pipe" >"$work/read" &
dd if="$part" iflag=direct bs=4M status=none | tee "$work/pipe" | tar -df - -C "$work" \
  || stop "The copy on the drive is not the same as the files."
wait $!
[ "$sent" = "$(cat "$work/read")" ] || stop "The checksum read from the drive is wrong."
echo "Read back from the drive: $SECONDS s"

[ "$before" = "$(files)" ] || stop "$run changed while it was packed."
new_size=$(size "$part")
mv -nT "$part" "$store/$name.tar"
# Written last: a run with a checksum file is complete.
echo "${sent%% *}  $name.tar" >"$store/$name.tar.sha256"
sync "$store/$name.tar" "$store/$name.tar.sha256" "$store"
# One move, so a run is never half deleted; the trap removes it.
mv -T "$run" "$work/original"
echo "Packed: $store/$name.tar, $old_size MB became $new_size MB. $run is deleted."
