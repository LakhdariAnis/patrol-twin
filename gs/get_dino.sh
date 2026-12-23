#!/usr/bin/env bash
# Builds the image with timm and downloads the pinned DINOv2-Small weights: gs/get_dino.sh
set -euo pipefail
cd "$(dirname "$0")/.."
repo=timm/vit_small_patch14_dinov2.lvd142m
revision=4610ca143709d58a633b6397a74412c2c3842454
file=data/models/dinov2_small.safetensors
sum=04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081

docker build -t patrol_twin_gs - < gs/Dockerfile.dino
mkdir -p "$(dirname "$file")"
[ -f "$file" ] || { curl -fL --retry 5 -o "$file.part" "https://huggingface.co/$repo/resolve/$revision/model.safetensors" && mv "$file.part" "$file"; }
echo "$sum  $file" | sha256sum -c
