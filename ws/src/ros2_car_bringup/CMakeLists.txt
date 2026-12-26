cmake_minimum_required(VERSION 3.8)
project(ros2_car_bringup)
find_package(ament_cmake REQUIRED)
install(DIRECTORY launch rviz config DESTINATION share/${PROJECT_NAME})
# maps/ of the repo: run.sh mounts it next to ws/. A new map file needs a new build.
install(DIRECTORY ../../../maps DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/drive_route.py scripts/patrol_route.py scripts/wasd_drive.py scripts/record_rgbd.py scripts/record_drive.py scripts/measure_speed.py scripts/look_test.py scripts/show_models.py scripts/check_route.py scripts/check_position.py scripts/run_world.py DESTINATION lib/${PROJECT_NAME})
ament_package()
