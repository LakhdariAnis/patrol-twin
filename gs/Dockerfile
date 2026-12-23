# Gaussian splatting image for the 3D map (steps 303-309). The ROS image stays separate.
# CUDA 12.4 runs on the host driver (CUDA 13.3). Extensions are built for the GTX 1650 (sm 7.5).
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS=4
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-pip python3-dev git ninja-build libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Wheels come from a local folder that gs/build.sh fills once, so a failed build downloads nothing again.
COPY requirements.txt /tmp/
RUN --mount=type=bind,from=wheels,target=/wheels \
    pip3 install --no-index --find-links /wheels -r /tmp/requirements.txt
# gsplat (nerfstudio) v1.5.3 compiled from source for this card: renderer and trainer.
# The PyPI wheel would compile at first use instead, inside a container that forgets it.
RUN pip3 install --no-build-isolation --no-deps \
      "git+https://github.com/nerfstudio-project/gsplat.git@937e29912570c372bed6747a5c9bf85fed877bae" \
    && python3 -c "import torch, gsplat, gsplat.csrc; print('gsplat', gsplat.__version__, 'compiled')"

WORKDIR /work

# Step 304e: texrecon (mvs-texturing) puts the photos on the mesh. Pinned commits; the build fetches MVE,
# rayint and mapmap, so their commits are pinned in its CMake file too. -march=native is dropped (image built
# here, run here, but keep it portable).
RUN apt-get update && apt-get install -y --no-install-recommends \
      cmake libpng-dev libjpeg-dev libtiff-dev libtbb-dev \
    && rm -rf /var/lib/apt/lists/* \
    && git clone https://github.com/nmoehrle/mvs-texturing.git /opt/mvs-texturing \
    && cd /opt/mvs-texturing && git checkout f3374298ac959cb5afe47a14e4d35d2ac7fbdbb1 \
    && sed -i 's|GIT_REPOSITORY  https://github.com/nmoehrle/mve.git|&\n    GIT_TAG         91c0f3fde0781399b2fe872d8e52e4899274a84a|; s|GIT_TAG         cuda|GIT_TAG         b62c8905f6dd11a179128517e814e0e00f9bb809|' elibs/CMakeLists.txt \
    && sed -i 's| -march=native||' CMakeLists.txt \
    && mkdir build && cd build && cmake -DCMAKE_BUILD_TYPE=Release .. && make -j4 texrecon \
    && cp apps/texrecon/texrecon /usr/local/bin/ && texrecon --help | head -3

# Step 304h: pyfqmr (quadric mesh simplification, numpy only) thins flat areas before texturing. Pinned wheel.
RUN pip3 install --no-deps pyfqmr==0.3.0 && python3 -c "import pyfqmr; print('pyfqmr ok')"
