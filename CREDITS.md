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

All in `ws/src/ros2_car_description/textures/`, made from 1k downloads, the walls (`wall_*`) and the floor (`floor_*`) from 2k downloads. `wall_*`, `floor_*`, `base_concrete_*`, `yard_*`, `deck_color`, `edge_shade`, `dry_scuff` and `dry_dust` (computed, no source) and the sign are made by `scripts/make_look.py`.

| What | Source | Licence |
|---|---|---|
| `concrete_floor_worn_001_*.jpg` | https://polyhaven.com/a/concrete_floor_worn_001 | CC0 1.0 |
| `white_plaster_02_*.jpg` | https://polyhaven.com/a/white_plaster_02 | CC0 1.0 |
| `painted_worn_brick_*.jpg`, the colour picture made paler | https://polyhaven.com/a/painted_worn_brick | CC0 1.0 |
| `wall_0_*.jpg` to `wall_9_*.jpg` (colour, bumps, shine), by `scripts/fine_look.py`: blocks of `Tiles010` and paint of `painted_plaster_wall` and `white_plaster_02`, repainted; chips of `PaintedPlaster015`; dirt shapes of `Leaking001`, `006` to `009` and `SurfaceImperfections003`, `008`, `015`; bare spots of `Concrete036` | `https://ambientcg.com/a/<name>`, for the two plasters `https://polyhaven.com/a/<name>` | CC0 1.0 |
| `floor_0_*.jpg` to `floor_8_*.jpg` (colour, bumps, shine), by `scripts/fine_look.py`: `concrete_floor_worn_001`, lighter; grain and repaired spot of `Concrete036`; cracks of `cracked_concrete_02`; dirt shapes of `dirty_concrete` and `SurfaceImperfections003`, `008`, `015`; the wheel marks are drawn by the script | `https://polyhaven.com/a/<name>`, for `Concrete036` and `SurfaceImperfections*` `https://ambientcg.com/a/<name>` | CC0 1.0 |
| `base_concrete_color.jpg`: `white_plaster_02`, greyer; the dirt is drawn by the script | see above | CC0 1.0 |
| `yard_color.jpg`, `yard_normal.jpg`, `yard_rough.jpg`, the asphalt outside, brightness changed | https://polyhaven.com/a/asphalt_02 | CC0 1.0 |
| `yard_sky.jpg`, the sky: the upper part of the 4k HDR, turned into a normal picture | https://polyhaven.com/a/abandoned_tank_farm_03 | CC0 1.0 |
| `deck_color.jpg`, the steel sheet of the ceiling: stains of `white_plaster_02` in light grey | see above | CC0 1.0 |
| `tag_*.png`, `motor_plate_*.png`, `label_flow_*.png`, `zinc_color.jpg`, `strut_color.png`, `strut_clean_color.png`: drawn by `scripts/make_look.py`, with rust from the two photos below | - | - |
| `dark_plastic.jpg`, `yellow_paint.jpg` and `grating.jpg`: drawn by `scripts/make_look.py`, with scratches of `painted_worn_brick`; `tank_plastic.jpg` also has fine marks of `concrete_floor_worn_001`, and splashes and scratches of ambientCG `SurfaceImperfections012` and `Scratches005` | see above | CC0 1.0 |
| Rust on the pumps, blue pipes, generator, steel posts and yellow paint (used by `scripts/dirt.py`): its shapes from `rusty_metal_02` | https://polyhaven.com/a/rusty_metal_02 | CC0 1.0 |
| Its colour from `rust_coarse_01` | https://polyhaven.com/a/rust_coarse_01 | CC0 1.0 |
| `tank_label.png`: drawn by `scripts/make_look.py`, no third-party picture | - | - |
| `tank_plastic.jpg`: stains of `white_plaster_02` in cream; the dirt is drawn by the script | see above | CC0 1.0 |
| `sign_flammable.png`: ISO 7010 W021, made with `rsvg-convert` from the SVG file | https://commons.wikimedia.org/wiki/File:ISO_7010_W021.svg | Public domain, as the file page says |
| `sign_electricity.png`: ISO 7010 W012, made with `rsvg-convert` from the SVG file | https://commons.wikimedia.org/wiki/File:ISO_7010_W012.svg | Public domain, as the file page says |
| `sign_no_flame.png`: ISO 7010 P003, made with `rsvg-convert` from the SVG file | https://commons.wikimedia.org/wiki/File:ISO_7010_P003.svg | Public domain, as the file page says |
| `sign_extinguisher.png`: ISO 7010 F001, made with `rsvg-convert` from the SVG file | https://commons.wikimedia.org/wiki/File:ISO_7010_F001.svg | Public domain, as the file page says |
| `panel_labels.png` and `screen_plant.png`: drawn by `scripts/make_look.py`, no third-party picture | - | - |
| `panel_paint.jpg` and `brushed_steel.jpg`: stains of `white_plaster_02`, in grey | see above | CC0 1.0 |
| `sign_rotating_parts.png`: "Sign016", its edge cut out | https://ambientcg.com/a/Sign016 | CC0 1.0 |
| `boiler_room.dds` and `boiler_room_dim.dds`, the picture seen in the water and the oil: made with `scripts/make_reflection.py` from the 1k HDR | https://polyhaven.com/a/boiler_room | CC0 1.0 |
| `oil_stain.png`: `Horror_Stain_04-512x512.png` from the "Horror Texture Pack" by Screaming Brain Studios, saved with 8 bits per colour | https://opengameart.org/content/horror-texture-pack | CC0 1.0 |

## Machines, furniture and tools

In `ws/src/ros2_car_description/models/`, made by `scripts/prepare_models.py`: moved to the zero point, some laid flat, with our own simple collision shape. A `*` stands for a whole group.

| Model | Source | Licence |
|---|---|---|
| `pump` | "Pump" by Ian Chen, Open Robotics, with rounder shapes (each triangle bent and split in 16 by `scripts/rounder.py`), its colours made darker and duller, with dust, rust (also in its bump picture) and oil painted by `scripts/dirt.py`: https://app.gazebosim.org/OpenRobotics/fuel/models/Pump | CC BY 4.0 |
| `generator` | "Generator" by Cole Biesemeyer, Open Robotics, made smaller (0.24 of its size), painted blue, with dust and rust painted by `scripts/dirt.py`: https://app.gazebosim.org/OpenRobotics/fuel/models/Generator | CC BY 4.0 |
| `valve` | "Valve", Open Robotics, made half as big: https://app.gazebosim.org/OpenRobotics/fuel/models/Valve | CC0 1.0 |
| `console` | "Control Console" by Nate Koenig and Cole Biesemeyer, Open Robotics, made smaller (0.75 of its size), with our own dark screens: https://app.gazebosim.org/OpenRobotics/fuel/models/Control%20Console | CC0 1.0 |
| `pipe_metal_*` and `pipe_pvc_*`, single pieces (`meshes/pipes_metal.glb`, `meshes/pipes_pvc.glb`) | https://polyhaven.com/a/modular_pipes | CC0 1.0 |
| `pump_row_outlet`, `pump_row_inlet`, `pump_row_big_pipe`, pieces of `blue_*` put together | https://polyhaven.com/a/modular_industrial_pipes_01 | CC0 1.0 |
| `pump_row_big_pipe` also has the round valve with a bolted lid: "DIN-EN Flanged Swing Type Check Valve" by Freek de With (3DCADengineer), made 1.6 times as big, bolts added to its flanges, painted blue with the rust of our pipes: https://sketchfab.com/3d-models/din-en-flanged-swing-type-check-valve-4838b7ede2df4d879a56fe769b5ff3e3 | see left | CC BY 4.0 |
| `pump_small_pipes`, `pump_1_small_pipes`, `pump_2_small_pipes`, `pump_3_wall_pipes`, `island_small_pipes`, `tank_small_pipes`: thin pipes, taps and holders, 0.55 and 0.30 of their size, put together | https://polyhaven.com/a/modular_pipes | CC0 1.0 |
| `pump_3_socket`: cable pipe and socket, put together | https://polyhaven.com/a/modular_electric_cables | CC0 1.0 |
| `pump_fittings`, `pump_1_fittings`, `pump_2_fittings`, `island_fittings` and `tank_parts`, the meters: "Manometer" by 3DDomino, with far fewer triangles, without its glass, needles turned, new colours | https://sketchfab.com/3d-models/manometer-2d8da64ae6734d0ca08eba1a011a03f3 | CC BY 4.0 |
| `pump_fittings` and `floor_grid`, the floor drains: "Metal Grate" by RBG_illustrations, made small and flat, new colours, in a frame of ours | https://sketchfab.com/3d-models/metal-grate-447bd0a790f8453cb4c4e50c02ab7618 | CC BY 4.0 |
| `pump_fittings`, `pump_1_fittings`, `pump_2_fittings` and `island_fittings`, the ends of the motor cables: "Cable gland PG9" by 3dltru, black | https://sketchfab.com/3d-models/cable-gland-pg9-6f4910bbd51e4d5ba71512cd72e7440c | CC BY 4.0 |
| `pump_fittings`, `pump_1_fittings`, `pump_2_fittings`, `island_fittings`, `tank_parts` and `panel_parts`, the rest: plates, nuts, pipe feet, cables, earth wires, lifting rings, pressure switch, chain, boxes, steel tubes, level glass and sensors, socket strip: plain shapes made by `scripts/fittings.py`; the pictures of all its parts are painted by `scripts/dirt.py` | - | - |
| `island_pipes`, `island_north`, `island_south`, pieces of `blue_*` put together | https://polyhaven.com/a/modular_industrial_pipes_01 | CC0 1.0 |
| `island_hangers` and `wall_pipe_*`, pieces put together | https://polyhaven.com/a/modular_pipes | CC0 1.0 |
| `pump_row_hangers` and `pump_row_posts`, pieces put together | https://polyhaven.com/a/modular_pipes | CC0 1.0 |
| `pump_cables` and `wall_cables`, pieces of `cable_*` put together | https://polyhaven.com/a/modular_electric_cables | CC0 1.0 |
| `pump_cover` (repainted yellow) and `pump_fan_cover` (repainted blue), single pieces in another size | https://polyhaven.com/a/modular_airduct_circular_01 | CC0 1.0 |
| `pipe_hanger`, a larger `pipe_metal_support` | https://polyhaven.com/a/modular_pipes | CC0 1.0 |
| `blue_*`, the flanged pieces painted blue, with rust, most of them with 4 times as many triangles so that they look round; the picture of the straight pipes is drawn by `scripts/dirt.py`; some in another size (`meshes/pipes_blue.glb`) | https://polyhaven.com/a/modular_industrial_pipes_01 | CC0 1.0 |
| `cable_*`, single pieces, 1.6 or 1.9 times as large (`meshes/cables.glb`) | https://polyhaven.com/a/modular_electric_cables | CC0 1.0 |
| `ceiling_pipes`, pieces put together | https://polyhaven.com/a/modular_pipes | CC0 1.0 |
| `duct`, pieces put together, wider and flatter, painted light grey | https://polyhaven.com/a/modular_airduct_rectangular_01 | CC0 1.0 |
| `duct_outlets`, painted light grey | https://polyhaven.com/a/modular_airduct_circular_01 | CC0 1.0 |
| `factory`, pieces put together; `window_steel` and `door_steel`, single pieces without their stone beams | https://polyhaven.com/a/modular_factory_facade | CC0 1.0 |
| `water_tower`: "Water tower" by Nate Koenig, Open Robotics, made half as big | https://app.gazebosim.org/OpenRobotics/fuel/models/Water%20tower | CC0 1.0 |
| `lamp`, made longer and wider (`meshes/lamp.glb`) | https://polyhaven.com/a/mounted_fluorescent_lights | CC0 1.0 |
| `flanged_*`, single pieces (`meshes/pipes_flanged.glb`) | https://polyhaven.com/a/modular_industrial_pipes_01 | CC0 1.0 |
| `compressor`, with dust and worn edges painted by `scripts/dirt.py` | https://polyhaven.com/a/old_military_compressor | CC0 1.0 |
| `barrel_red`, with dust and worn edges painted by `scripts/dirt.py` | https://polyhaven.com/a/Barrel_01 | CC0 1.0 |
| `barrel_blue_plastic` | https://polyhaven.com/a/Barrel_02 | CC0 1.0 |
| `barrel_blue_steel`, with dust and worn edges painted by `scripts/dirt.py` | https://polyhaven.com/a/barrel_03 | CC0 1.0 |
| `propane_tank`, with dust and worn edges painted by `scripts/dirt.py` | https://polyhaven.com/a/propane_tank | CC0 1.0 |
| `utility_box_blue`, with dust and worn edges painted by `scripts/dirt.py` | https://polyhaven.com/a/utility_box_01 | CC0 1.0 |
| `utility_box_green`, with dust and worn edges painted by `scripts/dirt.py` | https://polyhaven.com/a/utility_box_02 | CC0 1.0 |
| `power_box` and `power_box_closed`, the same with its door shut, with dust and worn edges painted by `scripts/dirt.py` | https://polyhaven.com/a/power_box_01 | CC0 1.0 |
| `desk`, its paint cleaner and shiny (`desk_paint.jpg`) | https://polyhaven.com/a/metal_office_desk | CC0 1.0 |
| `panel_switch`, `panel_lever`, `panel_main_lever`, and the same parts in the upper rows of `panel_wall`: parts of "Electrical Box", Open Robotics, in other sizes, painted black (`switch_box.jpg`), with our own labels and rings | https://app.gazebosim.org/OpenRobotics/fuel/models/Electrical%20Box | CC0 1.0 |
| `panel_wall` (the cabinet itself), `panel_conduits`, `electric_boxes`, `electric_conduits`, `console_conduit`: built by `scripts/panels.py`, because we found no free model | - | - |
| `tank`, `tank_*`, `bucket`, `floor_cable`, `south_conduits`: built by `scripts/tanks.py`, because we found no fitting free model; the levers of `tank_switches` are parts of "Electrical Box", see the line above | - | - |
| `desk_screen` and `desk_keyboard`: "MonitorAndKeyboard", Open Robotics, smaller and in black, with our own picture on the screen; the original is from https://opengameart.org/content/furniture-kit (CC0) | https://app.gazebosim.org/OpenRobotics/fuel/models/MonitorAndKeyboard | CC BY 4.0 |
| `glossy_cabinet`: "MetalCabinet", Open Robotics, painted dark blue and shiny (`cabinet_paint.jpg`) | https://app.gazebosim.org/OpenRobotics/fuel/models/MetalCabinet | CC BY 4.0 |
| `screen` | https://polyhaven.com/a/Television_01 | CC0 1.0 |
| `rack`, with dust and worn edges painted by `scripts/dirt.py` | https://polyhaven.com/a/worn_metal_rack | CC0 1.0 |
| `tool_cart`, with dust and worn edges painted by `scripts/dirt.py` | https://polyhaven.com/a/tool_cart | CC0 1.0 |
| `tool_chest`, with dust and worn edges painted by `scripts/dirt.py` | https://polyhaven.com/a/metal_tool_chest | CC0 1.0 |
| `toolbox`, with dust and worn edges painted by `scripts/dirt.py` | https://polyhaven.com/a/metal_toolbox | CC0 1.0 |
| `adjustable_wrench` | https://polyhaven.com/a/adjustable_wrench | CC0 1.0 |
| `pipe_wrench` | https://polyhaven.com/a/pipe_wrench | CC0 1.0 |
| `crowbar` | https://polyhaven.com/a/crowbar_01 | CC0 1.0 |
| `sledgehammer` | https://polyhaven.com/a/sledgehammer_01 | CC0 1.0 |
| `drill` | https://polyhaven.com/a/Drill_01 | CC0 1.0 |
| `jerrycan_metal`, with dust and worn edges painted by `scripts/dirt.py` | https://polyhaven.com/a/metal_jerrycan | CC0 1.0 |
| `jerrycan_plastic`, with dust and worn edges painted by `scripts/dirt.py` | https://polyhaven.com/a/plastic_jerrycan | CC0 1.0 |
| `fire_extinguisher` | https://polyhaven.com/a/korean_fire_extinguisher_01 | CC0 1.0 |
| `wet_floor_sign` | https://polyhaven.com/a/WetFloorSign_01 | CC0 1.0 |
| `broom` | https://polyhaven.com/a/plastic_broom | CC0 1.0 |
| `hose` | https://polyhaven.com/a/garden_hose_wall_mounted_01 | CC0 1.0 |
