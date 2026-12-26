#!/usr/bin/env bash
# Runs a command in the Gaussian splatting image on the Nvidia card: gs/run.sh nvidia-smi
# GS_IMAGE=patrol_twin_gs picks the image with DINO (gs/get_dino.sh).
# The repo is mounted at /work, so data/garage/ is kept between runs.
set -euo pipefail
cd "$(dirname "$0")/.."

tty_flag=(); [ -t 0 ] && tty_flag=(-it)
nvidia-smi -L >/dev/null 2>&1 || { echo "The Nvidia card is off: nvidia-smi fails on the host." >&2; exit 1; }

# Host user, so files written to data/ are not owned by root.
exec docker run --rm --init ${NIGHT:+--label patrol-night} "${tty_flag[@]}" --gpus all --ipc=host --entrypoint= \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/work" -w /work \
  "${GS_IMAGE:-ros2_car_gs}" "${@:-bash}"
