#!/usr/bin/env bash
# Tests pack_run.sh and unpack_run.sh with a small made-up run: there and back again, the noise,
# and failures that must delete nothing. A few seconds.
# Usage: ./scripts/test_pack.sh [folder]
#   folder   where the "drive" is made; default on the laptop. Give one on the external drive to
#            test with that.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -n "$(command -v ffmpeg)" ] || { echo "ffmpeg is missing." >&2; exit 1; }
name=test_pack_$$
run=ws/data/$name
tmp=$(mktemp -d)
drive=$(mktemp -d -p "${1:-$tmp}" test_pack_XXXXXX)
export RECORDINGS=$drive
trap 'rm -rf "${tmp:?}" "${drive:?}" "ws/data/${name:?}"' EXIT
fail() { echo "FAIL: $*" >&2; cat "$tmp/log" >&2; exit 1; }
sums() { (cd "$run" && find . -type f ! -name noise_added.txt | sort | xargs sha256sum); }

# Stamps 9.8 to 10.5: sorted by name, 10.0 would come before 9.8.
docker run --rm --network none --entrypoint= -u "$(id -u):$(id -g)" -v "$PWD/ws/data:/data" ros2_car:jazzy \
  python3 -c '
import os, sys, cv2, numpy as np
run, rng = "/data/" + sys.argv[1], np.random.default_rng(1)
for kind in ("rgb", "depth"): os.makedirs(f"{run}/{kind}")
rows = []
for i in range(8):
    t = f"{9.8 + i / 10:.6f}"
    colour = rng.integers(0, 256, (96, 128, 3), np.uint8)
    depth = np.full((96, 128), 3000 + i, np.uint16); depth[:9] = 0
    for kind, picture in (("rgb", colour), ("depth", depth)):
        cv2.imwrite(f"{run}/{kind}/{t}.png", picture, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    rows.append(f"{t} rgb/{t}.png {t} depth/{t}.png\n")
open(f"{run}/associations.txt", "w").writelines(rows)
open(f"{run}/camera.yaml", "w").write("height: 96\nwidth: 128\n")
open(f"{run}/run.yaml", "w").write("seed: 7\nnoise: {colour: 2.0, depth: 0.01}\n")
' "$name"
sums >"$tmp/before"

# Each failure: the script ends with an error for the right reason, every local file is still the
# same, and no tar is left on the drive.
must_fail() {
  local what=$1 reason=$2; shift 2
  if "$@" ./scripts/pack_run.sh "$name" >"$tmp/log" 2>&1; then fail "$what was not noticed"; fi
  grep -q "$reason" "$tmp/log" || fail "$what: another error than expected"
  sums | cmp -s - "$tmp/before" || fail "$what: local files are gone or changed"
  [ -z "$(ls -A "$drive")" ] || fail "$what: something is left on the drive"
  [ -z "$(ls -d ws/data/.pack_*/"$name" 2>/dev/null)" ] || fail "$what: a work folder is left"
  echo "ok: $what deletes nothing"
}

# A false ffmpeg that changes the last byte of the pictures it plays, and a false dd that changes
# byte $BYTE of the tar on the drive before it reads it. The last byte (-1) belongs to no file, so
# only the checksum can notice that one.
mkdir "$tmp/pixel" "$tmp/byte"
cat >"$tmp/pixel/ffmpeg" <<E
#!/usr/bin/env bash
[[ " \$* " == *" rawvideo "* ]] || exec $(command -v ffmpeg) "\$@"
$(command -v ffmpeg) "\$@" | python3 -c '
import sys
data = bytearray(sys.stdin.buffer.read()); data[-1] ^= 1; sys.stdout.buffer.write(data)'
E
cat >"$tmp/byte/dd" <<E
#!/usr/bin/env bash
for a in "\$@"; do [[ \$a != if=* ]] || python3 - "\${a#if=}" "\$BYTE" <<'P'
import sys
with open(sys.argv[1], 'r+b') as f:
    at = int(sys.argv[2]) % f.seek(0, 2)
    f.seek(at); old = f.read(1); f.seek(at); f.write(bytes([old[0] ^ 1]))
P
done
exec $(command -v dd) "\$@"
E
chmod +x "$tmp/pixel/ffmpeg" "$tmp/byte/dd"

must_fail "one changed pixel" "1 of 8 pictures differ" env PATH="$tmp/pixel:$PATH"
must_fail "one changed byte in the tar" "The copy on the drive is not the same" env BYTE=20000 PATH="$tmp/byte:$PATH"
must_fail "one changed byte outside the files" "The checksum read from the drive is wrong" env BYTE=-1 PATH="$tmp/byte:$PATH"
must_fail "no drive" "Is the external drive connected" env RECORDINGS="$tmp/not_there"
chmod a-w "$drive"
if [ -w "$drive" ]; then echo "skipped: read-only drive (exFAT has no file rights)"; else
  must_fail "a read-only drive" "is read-only" env; fi
chmod u+w "$drive"
mv "$run/depth/9.900000.png" "$tmp/"
if ./scripts/pack_run.sh "$name" >"$tmp/log" 2>&1; then fail "a missing depth picture was not noticed"; fi
mv "$tmp/9.900000.png" "$run/depth/"
echo "ok: a missing depth picture stops it"

./scripts/pack_run.sh "$name" >"$tmp/log" 2>&1 || fail "packing"
[ ! -e "$run" ] || fail "the local folder is still there"
./scripts/unpack_run.sh "$name" --clean >"$tmp/log" 2>&1 || fail "unpacking"
sums | cmp -s - "$tmp/before" || fail "the unpacked run is not the same"
echo "ok: packed and unpacked, all files the same"

for i in 1 2; do
  mv "$run" "$tmp/run$i"
  ./scripts/unpack_run.sh "$name" >"$tmp/log" 2>&1 || fail "unpacking with noise"
  sums >"$tmp/noisy$i"
done
cmp -s "$tmp/noisy1" "$tmp/noisy2" || fail "the noise is not the same twice"
[ "$(comm -12 <(sort "$tmp/before") <(sort "$tmp/noisy1") | grep -c png)" = 0 ] || fail "a picture has no noise"
if ./scripts/pack_run.sh "$name" >"$tmp/log" 2>&1; then fail "a run with noise was packed"; fi
echo "ok: noise in every picture, the same twice, and never packed"

mv "$run" "$tmp/run3"
./scripts/unpack_run.sh "$name" --every 3 >"$tmp/log" 2>&1 || fail "unpacking a part"
[ "$(cat "$run"/associations.txt | wc -l) $(ls "$run/rgb" | wc -l) $(ls "$run/depth" | wc -l)" = "3 3 3" ] || fail "not 3 pictures of 8"
[ -z "$(sums | grep png | sort | comm -23 - <(sort "$tmp/noisy1"))" ] || fail "a part has other pictures than the whole run"
rm "$run/noise_added.txt"
if RECORDINGS=$tmp/empty ./scripts/pack_run.sh "$name" >"$tmp/log" 2>&1; then fail "a part of a run was packed"; fi
grep -q "only a part" "$tmp/log" || fail "a part of a run: another error than expected"
echo "ok: every 3rd picture, the same as in the whole run, and never packed"
rm -r "$run"
printf X | dd of="$drive/$name.tar" bs=1 seek=20000 conv=notrunc status=none
if ./scripts/unpack_run.sh "$name" >"$tmp/log" 2>&1; then fail "a damaged tar was unpacked"; fi
[ ! -e "$run" ] || fail "a damaged run was left in ws/data"
echo "ok: a damaged tar is not unpacked"
