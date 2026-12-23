# Credits

Third-party models used by this project.

## Neural network

| What | Version | Source | Licence |
|---|---|---|---|
| DINOv2-Small weights (`vit_small_patch14_dinov2.lvd142m`), by Meta AI | Hugging Face revision `4610ca143709d58a633b6397a74412c2c3842454`, SHA-256 `04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081` | https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m (original: https://github.com/facebookresearch/dinov2) | Apache 2.0, as the model card and the original repository say. The `config.json` next to the weights still says `cc-by-nc-4.0`. |
| timm, the library that runs the model | 1.0.12 | https://github.com/huggingface/pytorch-image-models | Apache 2.0 |

The weights are downloaded by `gs/get_dino.sh` and are not in this repository.

## Robot

Copied from the project ros2_car, with its credits.

| What | Source | Licence |
|---|---|---|
| Robot body and wheels (`zeery_*.glb`): "ZEERY Autonomous Delivery Robot" by eltayerkebulan, recoloured, its lettering removed and the wheels split off | https://sketchfab.com/3d-models/zeery-autonomous-delivery-robot-351bfef8e7f6496ea78a72f0b45e1d12 | CC BY 4.0 |
| Lidar shape (`hokuyo_ust10.stl`): Hokuyo UST-10 from Clearpath's `clearpath_common` | https://github.com/clearpathrobotics/clearpath_common | BSD, see `ws/src/ros2_car_description/meshes/LICENSE.clearpath_common` |

## Room

All in `ws/src/ros2_car_description/textures/`, 1k size.

| What | Source | Licence |
|---|---|---|
| `concrete_floor_worn_001_*.jpg` | https://polyhaven.com/a/concrete_floor_worn_001 | CC0 1.0 |
| `white_plaster_02_*.jpg` | https://polyhaven.com/a/white_plaster_02 | CC0 1.0 |
| `painted_worn_brick_*.jpg`, the colour picture made paler | https://polyhaven.com/a/painted_worn_brick | CC0 1.0 |
| `boiler_room.dds` and `boiler_room_dim.dds`, the picture seen in the water and the oil: made with `scripts/make_reflection.py` from the 1k HDR | https://polyhaven.com/a/boiler_room | CC0 1.0 |
| `oil_stain.png`: `Horror_Stain_04-512x512.png` from the "Horror Texture Pack" by Screaming Brain Studios, saved with 8 bits per colour | https://opengameart.org/content/horror-texture-pack | CC0 1.0 |
