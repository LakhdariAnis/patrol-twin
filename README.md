# patrol-twin

A robot that patrols a simulated industrial pump room and finds unusual changes. Simulation only: there is no real robot. Work in progress.

![The pump room, seen by the robot's camera in high quality](docs/pump_room.jpg)

What works today:

- The robot patrols the finished pump room (12 x 10 m) by itself: Nav2 drives it along a fixed route, and it finds its place on a map with its lidar. Camera, depth camera, lidar and IMU are simulated, and one command records a whole patrol.
- North: 3 pumps with their pipes, valves, meters, drains and cables, each a little different. Middle: a pipe island with a generator, thin pipes, taps, meters and a chain. West: two water tanks with a level glass, a drain, meters and cables, a platform, a compressor with its air hose, and barrels. South: a rack, tools and power boxes. East: electrical panels, a desk with a screen, a console and a glossy cabinet.
- Walls, floor and concrete bases have painted dirt: dust, dried runs, worn paint, old stains. No stain, crack or run is there twice; the fine grain comes from the same photos, each time another part.
- The machines look used: rust at flanges, bolts and low edges, dust on top sides, oil below the pumps' shafts, runs and splashes on the tanks, worn edges and dust on barrels, boxes and tools. The electrical panels and the desk are nearly clean on purpose. Copies of a part share their marks, so those are soft.
- Two quality modes: a fast one for checks and a sharp one for recordings.

Known limits:

- The patrol follows straight lines between fixed corners that were checked before. It does not plan its own way, because low things are free floor on its map. There is no change detection in this room yet.
- Two patrols with the same seed are not exactly the same: Nav2 steers a little differently each time.
- The lidar looks at one height, 0.68 m. Lower things, such as the concrete bases, the tool chest and a part of the generator, are free floor on the map.
- Nothing moves while the robot drives. Light, loose things, dry marks, route, speed and camera noise can differ from run to run, but not during one.
- Reflections are a fixed picture of another room. Light does not bounce off floor and walls as it does in reality.
- High quality runs about 3 to 7 times slower than real life on a laptop with a GTX 1650 (4 GB), depending on what else runs, and uses about 3.7 GB of its memory, so close other programs that use the graphics card. Low quality uses about 3.0 GB and runs at 0.96 of real speed when nothing else runs.
- The robot can bump only into simple boxes and cylinders around the machines, not into their exact shapes.
- "The robot did not touch anything" is calculated from the driven path and these simple shapes. No sensor measures it.

## Start it

Needs Linux with Docker and about 15 GB free. An Nvidia card is used when present.

```
./setup.sh                             # builds the ros2_car:jazzy image, once
./run.sh colcon build --symlink-install --base-paths src
./run.sh                               # opens a shell in the container; run it again for a second shell
```

In the first shell, start the room with the robot:

```
ros2 launch ros2_car_bringup sim.launch.py              # with the Gazebo window
ros2 launch ros2_car_bringup sim.launch.py gui:=false   # without a window
ros2 launch ros2_car_bringup sim.launch.py quality:=high   # sharp pictures and shadows, slower
```

In a second shell, drive it:

```
ros2 run ros2_car_bringup drive_route.py --ros-args -p route:=short_route   # a small square, about 1 minute
ros2 run ros2_car_bringup drive_route.py                                    # the whole patrol route
ros2 run ros2_car_bringup wasd_drive.py                                     # with the keyboard
```

`drive_route.py` steers by Gazebo's exact position. That is only to repeat the same drive; the change detector never uses it.

`quality:=low` (the default) is fast and only for checks. `quality:=high` is for everything that is recorded or shown. All settings of both are in `config/quality.yaml`.

Record a scripted drive, without a window. It saves the colour and depth pictures, the lens, the quality mode and the paths in `ws/data/<name>/`, in the layout that `gs/train.py` reads. High mode takes 10 pictures per second. A missing picture ends it with an error:

```
./scripts/record_drive.sh drive1 high        # the small square
./scripts/record_drive.sh test1 high 10      # only 10 simulated seconds
./scripts/record_drive.sh patrol1 high 0 loop_route   # the whole patrol route
./scripts/record_drive.sh video1 high 0 short_route 30   # 30 pictures per second, for a smooth video
```

`groundtruth.txt` in that folder is Gazebo's exact position of the camera. It is only for scoring; the detector must never use it.

Make each run a little different. One number, the seed, picks the light, how the loose things stand (bucket, broom, hose, tool cart), whether there is a dry scuff or dust on the floor, the route (each corner moves at most 10 cm), the speed and the strength of the camera noise. The same seed gives the same run file again:

```
docker run --rm -u $(id -u):$(id -g) -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/make_run.py --seed 12 --kind learn_light
RUN=ws/data/runs/learn_light_12.yaml ./scripts/record_drive.sh drive12 high
```

The first line writes the run file with every chosen value, the second drives the run's own patrol route at its own speed, records it and saves the file as `run.yaml` in the recording. For your own start: `sim.launch.py run:=/home/dev/ws/data/runs/learn_light_12.yaml`. The kinds are `learn_same`, `learn_light`, `tune`, `test` and `map`; the ranges are in `config/runs.yaml`. Some values are only for `test`: the script refuses them for every other kind. Seed 0, the kind `map` and no run file give the frozen room and the normal route. `python3 scripts/make_run.py --selftest`, in the same container, checks 1000 seeds and puts 300 of them into the world file (about 25 seconds).

Put faults into the room. `config/faults.yaml` lists 36 of them: missing parts, tools (lost on the floor, or a large thing at a wrong place) and puddles of dark oil, 10 of each for the test and 2 of each for tuning, with their place, size and zone. Choose them by name:

```
docker run --rm -u $(id -u):$(id -g) -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/make_run.py --seed 121 --kind test --faults pump_2_cover panel_switch_2
```

This writes `ws/data/runs/test_121_faults.yaml`. Without `--faults` the same seed gives the healthy twin, `test_121.yaml`: the same light, loose things, route and noise, and no fault. Test faults are refused for tuning, tuning faults for the test, and all faults for learning. The list is only for making and scoring runs; a detector must never read it, or the `run.yaml` of a recording.

Every recording keeps the finished world file as `world.sdf`. When its run file has no faults, `record_drive.sh` checks that the world is the frozen room, changed only by the run's own values, and ends with an error when it is not. Do it yourself, or test the check with healthy worlds and with each fault (about 12 seconds):

```
docker run --rm -u $(id -u):$(id -g) -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/check_healthy.py ws/data/drive12
docker run --rm -u $(id -u):$(id -g) -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/check_healthy.py --selftest
```

All 37 runs of the project, with their kind, seed, twin and faults, are in `config/run_list.yaml`. Check the route, the values and the faults of every one (about 10 seconds). Things to bump into must stay 0.8 m from the route line, puddles 0.55 m, so that the robot does not drive through them:

```
docker run --rm -u $(id -u):$(id -g) -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/make_run_list.py --check
```

Without `--check` it makes a new list when there is none. It takes the next number as a seed and throws it away when its values do not fit the run or when something stands too close to its route; the reasons are at the end of the list.

Prove that the camera can see every fault from the route of its own run (about 25 minutes, one start of Gazebo after the other):

```
./scripts/check_visible.sh               # all runs with faults
./scripts/check_visible.sh test_tool_2   # take the pictures of one run again, then print the whole table
```

It puts the camera on up to 12 places per fault along the route, also in the full turns, once with and once without the faults. The pixels that differ and lie at the place of the fault are what the camera sees of it. A fault passes when it is at least 20 pixels wide and 200 in total from at least 3 places, 20 cm or 10 degrees apart. A toolbox behind the generator tests the check itself: from the south side it must fail. The page with the best view of each fault is `ws/data/room/s210_all_faults.jpg`.

Move a recording to the external drive, and bring it back (needs `ffmpeg` on the laptop):

```
./scripts/pack_run.sh patrol1            # to the drive; then deletes ws/data/patrol1
./scripts/unpack_run.sh patrol1          # back to ws/data/patrol1; the drive keeps its copy
./scripts/unpack_run.sh patrol1 --clean  # without camera noise
./scripts/unpack_run.sh patrol1 --every 4   # only every 4th picture, for a laptop without much room
./scripts/test_pack.sh                   # tests both with a small made-up run
```

The colour pictures become one lossless video, and the whole run one tar file. The local folder is deleted only when every pixel and the checksum read back from the drive are right. Another folder than the drive of this laptop: `RECORDINGS=<folder> ./scripts/pack_run.sh patrol1`.

Gazebo's pictures are stored clean. The camera noise is not from Gazebo: it is made up and added afterwards, when a run is unpacked. Its strength is in the `run.yaml` of the run, as `noise: {colour: 2.0, depth: 0.002}`: the standard deviation, for colour of 255 and for depth as a share of the distance. The same seed gives exactly the same noise. A recording without a run file comes back without noise.

The room is frozen, so that all recordings show the same one. `config/room.sha256` holds a checksum of every file of the worlds, meshes, textures and models, and of the lists `config/faults.yaml` and `config/run_list.yaml`. Every recording checks it first and stops when a file is changed or missing; new files are allowed. Check it yourself (no output means unchanged):

```
sha256sum -c --quiet config/room.sha256
```

Measure the speed and the GPU memory, without a window (about 90 seconds):

```
./scripts/measure_speed.sh 60 low      # or high
```

Try lamps, puddles and walls in a separate test room, `worlds/test_look.sdf`. It takes pictures with the robot's camera and measures a 10 second recording, in `ws/data/test_look/<setting>/`:

```
./scripts/test_look.sh 4_soft          # 4 or 6 lamps, _none, _hard or _soft shadows; or sun_only
./scripts/test_look.sh 4_soft shots    # only the pictures
```

Look at all machine models, with their names, and measure the GPU memory. The pictures land in `ws/data/models/`:

```
python3 scripts/test_models.py         # checks size, collision shape and credits
./scripts/show_models.sh               # about 1 minute; add `shots` for only the pictures
```

The map of the room is `maps/pump_room`, drawn by slam_toolbox from the lidar while the robot drove the patrol route. Test how well the robot finds itself on it: it drives the route in low quality, without a window, and AMCL compares the lidar with the map. The script prints the distance to Gazebo's true position, which is used only for this score and to steer the drive (about 5 minutes):

```
./scripts/room_map.sh check normal                                          # the frozen room
RUN=ws/data/runs/tune_12.yaml ./scripts/room_map.sh check seed12            # the room, route and speed of a run
./scripts/room_map.sh make <new name>                                       # draws another map; never replaces one
```

See what the map does not show, make the pictures of the map and the errors, or the pictures of a video (in the container, a few seconds, the video about a minute):

```
docker run --rm -u $(id -u):$(id -g) -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/map_report.py missing
docker run --rm -u $(id -u):$(id -g) -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/map_report.py pictures ws/data/room_map/pictures normal seed12
docker run --rm -u $(id -u):$(id -g) -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/map_report.py frames ws/data/room_map/frames normal
```

Watch it with windows: `ros2 launch ros2_car_bringup localization.launch.py`. A new map file is found after a new build.

Take pictures of the pump room at any spot, with the robot's camera in high quality (x, y in metres, heading in degrees). They land in `ws/data/room/<name>/`:

```
./scripts/room_shots.sh row photo:6.2,4.0,115
```

Check that nothing stands closer than 0.9 m to the patrol route, and that the zones fill the room. It reads the world file, so Gazebo does not need to run:

```
./run.sh bash -c 'source ~/ws/install/setup.bash && ros2 run ros2_car_bringup check_route.py'
```

With a run file behind it (`check_route.py ~/ws/data/runs/learn_light_12.yaml`) it checks the world and the shifted route of that run. The limit is then 0.8 m.

The look of the whole room is in `ws/src/ros2_car_description/worlds/look.xacro` (lamps, light, materials) and at the top of `scripts/make_look.py` (colours, block size). All walls and the whole floor have many layers of dirt with their own shine and bumps: `scripts/fine_look.py`. `make_look.py wall_3 floor_7` makes only these two pieces again. The room size, the windows and the door are in `worlds/pump_room.yaml`; the collision boxes, the roof, the duct, the pipes and the lamps in `pump_room.sdf` do not follow them. The room is frozen, so a change also needs a new `config/room.sha256`. After a change in `make_look.py` or the yaml, make the pictures again (needs `data/candidates/`) and build:

```
docker run --rm -u $(id -u):$(id -g) -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/make_look.py
```

The world file uses `look.xacro`, so `gz sim pump_room.sdf` alone does not work: start it with `sim.launch.py`.

The models are already in the repository. To make them again from the downloads (needs Blender 5.3 and `data/candidates/`, which is not in the repository): `python3 scripts/get_2k_models.py`, then `blender -b --python-exit-code 1 -P scripts/prepare_models.py`. The electrical panels are built in `scripts/panels.py`; their labels are listed in `scripts/panel_labels.py`. The tanks, the platform and the bucket are built in `scripts/tanks.py`. The colours and strengths of dust, rust and oil are at the top of `scripts/dirt.py`. The small parts of the pumps and the pipe island (meters, drains, cables, feet, chain, round valve) are in `scripts/fittings.py`, their thin pipes in the functions `..._small_pipes()` and `pump_3_wall_pipes()` of `scripts/prepare_models.py`; they need `python3 scripts/get_parts.py` first. `scripts/rounder.py` makes the pump, the blue pipes, valves and wheels rounder than their downloads. The four ISO signs in `textures/` are made with `rsvg-convert`, see `CREDITS.md`. Sharper photo textures: `python3 scripts/get_2k_textures.py`.

## Let the robot patrol by itself

One command drives a run of `config/run_list.yaml` with Nav2, records it in high quality and moves it to the external drive:

```
./scripts/patrol.sh tune_healthy                 # the recording gets the name of the run
./scripts/patrol.sh tune_healthy second_try      # or another name
QUALITY=low ROUTE=short_route RECORDINGS=ws/data/trial ./scripts/patrol.sh tune_healthy try1   # a quick check, about 2 minutes
```

The folder in `RECORDINGS` must exist. The robot steers by its own idea of where it is: the lidar, the map and its wheels (AMCL). Gazebo's exact position is written down only for scoring. The script first checks the frozen room and that the route of the run is free. In the first seconds it also checks the world that Gazebo got: a healthy run with a fault in it is stopped, and does not reach the drive. The recording also holds `slam_poses.txt` (where the robot believes the camera was, for every picture), `run.yaml`, `quality.yaml`, `world.sdf`, the logs, and `patrol.yaml` with the git commit, the checksum of the room, the peak GPU memory and the time.

It ends with 0 when all is good, 2 when the robot did not arrive, 3 when pictures are missing, 4 when the room is not the frozen one or the route is not free, 5 when a disk is full or gone or packing failed, and 1 for anything else. After an error in the drive or the recording, what was recorded stays in `ws/data/<name>/`.

Numbers, a picture of the paths, and the pictures of a video, from recordings that are unpacked again:

```
docker run --rm -u $(id -u):$(id -g) -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/patrol_report.py numbers ws/data/<one> ws/data/<two>
docker run --rm -u $(id -u):$(id -g) -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/patrol_report.py picture paths.png ws/data/<one> ws/data/<two>
docker run --rm -u $(id -u):$(id -g) -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/patrol_report.py frames ws/data/frames ws/data/<one>
```

"Nearest distance" is calculated from the driven path and the simple shapes of the world file. No sensor measures it.

To send the robot to a spot yourself, with windows: `ros2 launch ros2_car_bringup nav.launch.py`, then "Nav2 Goal" in RViz. Nav2 then plans its own way; it does not know the low things.

## Record all runs in one night

First the 3D map is trained, then every run of `config/run_list.yaml` is recorded, one after another:

```
./scripts/night.sh --check          # starts nothing: is all ready, what is left, how long will it take
./scripts/night.sh                  # start; Ctrl-C stops it
./scripts/night.sh learn_same_3     # only this run
cat ws/data/night/status.md         # how far it is
```

Start it again with the same command: runs that are complete on the drive are skipped. The laptop stays awake as long as it runs, also with the lid closed.

A run that fails, or takes longer than 32 minutes (twice the measured time), does not stop the night. Its files go to `failed/` next to the recordings, the reason to `ws/data/night/night.log`, and it gets one second try with the same seed after all others. Before each run there must be 15 GB free on the laptop and 10 GB on the drive, and the laptop must be on its charger. If not, the night stops there, never in the middle of a run.

## Make the 3D map of the room

The 3D map is made of about a million small soft coloured blobs ("3D Gaussian splatting"). It can draw the picture the camera should see from any place. It learns from one recording, the run `map`: normal light, nothing moved, two laps, the second one 10 cm further in. The map uses the robot's own idea of its place and corrects it a little while it learns; Gazebo's exact position is not used.

```
./scripts/patrol.sh map                                      # record it, about 20 minutes
./scripts/train_map.sh                                       # the full map and its score, in the image of gs/build.sh
```

The map lands in `ws/data/map_gs/`. It learns from every 4th picture, because all of them would not fit in the memory. The pictures are unpacked for the training and deleted afterwards; the run stays on the drive.

`patrol.sh` sets 1 of 6 pictures of this run aside before any training, 3 seconds of every 18, and lists them in `heldout.txt`. The map never learns from them. `score_map.py` compares them with what the map draws at the same place: the likeness of the colours (PSNR, in dB, higher is better) and the error in depth, also for each wall, the floor and the ceiling.

## What is where

- `ws/src/ros2_car_description`: the robot and the room (`worlds/pump_room.sdf`, its look in `worlds/look.xacro`, its size, windows, door, robot start, routes and quiet and noisy zones in `pump_room.yaml`)
- `ws/src/ros2_car_description/models`: the machines, pipe pieces, furniture and tools
- `ws/src/ros2_car_bringup`: launch files, settings and scripts
- `config/`: the quality modes, what may differ from run to run, the faults, the list of runs, and the detector's settings
- `maps/`: the flat maps drawn from the lidar: the pump room, and the garage of the older recordings
- `gs/`: the 3D map and the change detectors, tried on older recordings
- `CREDITS.md`: third-party models and their licences

The robot and its settings come from an earlier project, ros2_car. Step numbers in their comments belong to that project.
