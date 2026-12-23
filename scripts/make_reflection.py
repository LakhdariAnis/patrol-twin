#!/usr/bin/env python3
"""Turn a round-view HDR picture into the cube of 6 pictures (.dds) that Gazebo shows as a reflection.

Gazebo draws no real mirror images: a shiny surface shows this fixed picture instead.
Usage, in the container (it has numpy and OpenCV): make_reflection.py in.hdr out.dds [size] [brightness]
Made boiler_room.dds (water) with 256 and 0.06, and boiler_room_dim.dds (oil) with 64 and 0.005.
A higher brightness gives stronger reflections.
"""
import struct
import sys

import cv2
import numpy as np


def main(source, target, size=256, brightness=0.06):
    hdr = cv2.imread(source, cv2.IMREAD_UNCHANGED)[:, :, :3].astype(np.float32)
    hdr *= brightness / np.median(hdr)
    picture = (np.clip(hdr / (1 + hdr * 0.35), 0, 1) ** (1 / 2.2) * 255).astype(np.float32)
    height, width = picture.shape[:2]
    line = (np.arange(size) + 0.5) / size * 2 - 1
    u, v = np.meshgrid(line, line)
    one = np.ones_like(u)
    data = b''
    # The directions of the 6 sides, in the order of a DDS file: +x -x +y -y +z -z.
    for x, y, z in [(one, -v, -u), (-one, -v, u), (u, one, v), (u, -one, -v), (u, -v, one), (-u, -v, -one)]:
        around = np.arctan2(y, x)
        up = np.arcsin(-z / np.sqrt(x * x + y * y + z * z))  # -z: Gazebo reads the cube upside down
        side = cv2.remap(picture, ((around / (2 * np.pi) + 0.5) * width).astype(np.float32),
                         ((0.5 - up / np.pi) * height).astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_WRAP)
        n = size
        while True:  # each side again at half the size, down to 1 pixel: used for blurry reflections
            data += cv2.cvtColor(side.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2BGRA).tobytes()
            if n == 1:
                break
            n //= 2
            side = cv2.resize(side, (n, n), interpolation=cv2.INTER_AREA).reshape(n, n, 3)
    head = b'DDS ' + struct.pack('<7I44x', 124, 0x2100F, size, size, size * 4, 0, size.bit_length())
    head += struct.pack('<8I', 32, 0x41, 0, 32, 0xFF0000, 0xFF00, 0xFF, 0xFF000000)
    head += struct.pack('<5I', 0x401008, 0xFE00, 0, 0, 0)
    with open(target, 'wb') as f:
        f.write(head + data)


if __name__ == '__main__':
    args = sys.argv[1:]
    main(args[0], args[1], *(kind(a) for kind, a in zip((int, float), args[2:])))
