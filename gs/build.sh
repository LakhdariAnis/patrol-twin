#!/usr/bin/env bash
# Builds the Gaussian splatting image: gs/build.sh
# Python wheels are downloaded once into ~/.cache/ros2_car_gs/wheels and reused by every build.
set -euo pipefail
cd "$(dirname "$0")"
wheels=~/.cache/ros2_car_gs/wheels
mkdir -p "$wheels"
python3 -m pip download -q -d "$wheels" -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  --python-version 3.10 --implementation cp --abi cp310 --abi none --abi abi3 --only-binary=:all: \
  --platform manylinux2014_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux_2_28_x86_64 --platform any \
  --timeout 120 --retries 20
docker build --build-context wheels="$wheels" -t ros2_car_gs .
