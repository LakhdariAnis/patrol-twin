# patrol-twin

A robot that patrols a simulated room and finds unusual changes. Simulation only: there is no real robot. Work in progress.

What runs today: the robot stands in a 12 x 10 m room and drives a scripted route, with a camera, a depth camera, a lidar and an IMU. The room is a closed hall: walls, floor, three windows with glass and a view, a closed door, and a steel ceiling with beams, an air duct, pipes and lamps. A row of 3 pumps with their pipes and valves stands along the north wall. In the middle stands a pipe island: a generator behind four thick pipes with valves. More pipes run along the other walls. On the east side stand electrical panels, a desk with a screen, a console and a glossy cabinet; nothing on them moves. The tools and the tanks are still missing. It does not patrol by itself yet.

## Start it

Needs Linux with Docker and about 15 GB free. An Nvidia card is used when present.

```
./setup.sh                             # builds the ros2_car:jazzy image, once
./run.sh colcon build --symlink-install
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

The script steers by Gazebo's exact position. That is only to repeat the same drive; the change detector never uses it.

`quality:=low` (the default) is fast and only for checks. `quality:=high` is for everything that is recorded or shown. All settings of both are in `config/quality.yaml`.

Record a scripted drive, without a window. It saves every colour and depth picture and the quality mode in `ws/data/<name>/`, and counts the pictures:

```
./scripts/record_drive.sh drive1 high        # the small square
./scripts/record_drive.sh test1 high 10      # only 10 simulated seconds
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

Take pictures of the pump room at any spot, with the robot's camera in high quality (x, y in metres, heading in degrees). They land in `ws/data/room/<name>/`:

```
./scripts/room_shots.sh row photo:6.2,4.0,115
```

Check that nothing stands closer than 0.9 m to the patrol route. It reads the world file, so Gazebo does not need to run:

```
./run.sh bash -c 'source ~/ws/install/setup.bash && ros2 run ros2_car_bringup check_route.py'
```

The look of the whole room is in `ws/src/ros2_car_description/worlds/look.xacro` (lamps, light, materials) and at the top of `scripts/make_look.py` (colours, block size). The room size, the windows and the door are in `worlds/pump_room.yaml`; the collision boxes, the roof, the duct, the pipes and the lamps in `pump_room.sdf` do not follow them. After a change in `make_look.py` or the yaml, make the pictures again (needs `data/candidates/`) and build:

```
docker run --rm -u $(id -u):$(id -g) -v "$PWD:/work" -w /work ros2_car:jazzy python3 scripts/make_look.py
```

The world file uses `look.xacro`, so `gz sim pump_room.sdf` alone does not work: start it with `sim.launch.py`.

The models are already in the repository. To make them again from the downloads (needs Blender 5.3 and `data/candidates/`, which is not in the repository): `python3 scripts/get_2k_models.py`, then `blender -b --python-exit-code 1 -P scripts/prepare_models.py`. The electrical panels are built in `scripts/panels.py`; their labels are listed in `scripts/panel_labels.py`.

## What is where

- `ws/src/ros2_car_description`: the robot and the room (`worlds/pump_room.sdf`, its look in `worlds/look.xacro`, its size, windows, door, robot start and routes in `pump_room.yaml`)
- `ws/src/ros2_car_description/models`: the machines, pipe pieces, furniture and tools
- `ws/src/ros2_car_bringup`: launch files, settings and scripts
- `config/`: the quality modes and the detector's settings
- `gs/`: the 3D map and the change detectors, tried on older recordings
- `CREDITS.md`: third-party models and their licences

The robot and its settings come from an earlier project, ros2_car. Step numbers in their comments belong to that project. `localization.launch.py` and `nav.launch.py` need a map of this room, which does not exist yet.
