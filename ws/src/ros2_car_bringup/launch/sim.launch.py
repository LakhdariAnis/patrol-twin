"""Start Gazebo with a world and put the car in it. gui:=false runs without a window.

quality:=low|high picks the camera settings and the shadows from config/quality.yaml.
fps:=10 changes the camera pictures per second; 0 (the default) keeps those of the mode.
world:= picks another file in worlds/; the default is the pump room.
run:=<file> changes the light, the loose things and the marks on the floor as a run file of scripts/make_run.py says,
and puts its faults in (parts gone, tools, puddles); without it the room is the frozen one. The room files themselves never change.
world_out:=<folder> keeps the finished world file there, for scripts/check_healthy.py.
gravity:=false: the robot stays exactly where it is put, only for comparing pictures (scripts/check_visible.py).
x:=, y:=, yaw:= set where the car starts (default: the world origin).
"""
import os
import sys
import tempfile
import xml.etree.ElementTree as ET

import yaml
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

sys.path.insert(0, os.path.join(get_package_prefix('ros2_car_bringup'), 'lib', 'ros2_car_bringup'))
from run_world import load  # noqa: E402


def start_world(context):
    """Start Gazebo with the world file, without its shadows when the quality mode says so.

    load() puts it through xacro first, so it can use the shared look in worlds/look.xacro, and then applies
    the run file.
    """
    with open(os.path.expanduser('~/config/quality.yaml')) as f:
        settings = yaml.safe_load(f)[LaunchConfiguration('quality').perform(context)]
    path = os.path.join(get_package_share_directory('ros2_car_description'), 'worlds',
                        LaunchConfiguration('world').perform(context) + '.sdf')
    world = load(path, os.path.expanduser(LaunchConfiguration('run').perform(context)))
    if not settings['shadows']:
        for tag in (*world.iter('cast_shadows'), *world.iter('shadows')):
            tag.text = 'false'
    if LaunchConfiguration('gravity').perform(context) == 'false':
        ET.SubElement(world.find('world'), 'gravity').text = '0 0 0'
    folder = LaunchConfiguration('world_out').perform(context) or tempfile.mkdtemp()
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, os.path.basename(path))
    world.write(path)
    # -r starts the simulation running; -s runs only the simulation "server".
    return [ExecuteProcess(cmd=['gz', 'sim', '-r', '-s', path], output='screen')]


def generate_launch_description():
    world_name = LaunchConfiguration('world')
    quality, fps = LaunchConfiguration('quality'), LaunchConfiguration('fps')
    model = os.path.join(get_package_share_directory('ros2_car_description'),
                         'urdf', 'ros2_car.urdf.xacro')
    robot_description = ParameterValue(Command(['xacro ', model, ' quality:=', quality, ' fps:=', fps]), value_type=str)
    bridge = os.path.join(get_package_share_directory('ros2_car_bringup'),
                          'config', 'bridge.yaml')
    rviz_config = os.path.join(get_package_share_directory('ros2_car_bringup'),
                               'rviz', 'sim.rviz')
    ekf = os.path.join(get_package_share_directory('ros2_car_bringup'),
                       'config', 'ekf.yaml')
    gui = LaunchConfiguration('gui')

    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='pump_room',
                              description='world file name in worlds/, without .sdf'),
        DeclareLaunchArgument('quality', default_value='low', choices=['low', 'high'],
                              description='low = fast, for checks; high = for all we record or show'),
        DeclareLaunchArgument('fps', default_value='0',
                              description='camera pictures per second, 0 = as the quality mode says'),
        DeclareLaunchArgument('run', default_value='',
                              description='run file of scripts/make_run.py; empty = the frozen room'),
        DeclareLaunchArgument('world_out', default_value='',
                              description='folder for the finished world file; empty = a temporary one'),
        DeclareLaunchArgument('gravity', default_value='true', choices=['true', 'false'],
                              description='false = nothing falls or drives, for exact camera places'),
        DeclareLaunchArgument('gui', default_value='true',
                              description='false = no Gazebo window'),
        DeclareLaunchArgument('x', default_value='0.0', description='car start x in the world (m)'),
        DeclareLaunchArgument('y', default_value='0.0', description='car start y in the world (m)'),
        DeclareLaunchArgument('yaw', default_value='0.0', description='car start heading (rad)'),
        DeclareLaunchArgument('rviz', default_value='false',
                              description='true = also open RViz with the sensor view'),
        OpaqueFunction(function=start_world),
        # Tells the recorders which mode and fps run, so every recording can save them.
        ExecuteProcess(cmd=['ros2', 'topic', 'pub', '--rate', '0.2',
                            '--qos-durability', 'transient_local', '--qos-reliability', 'reliable',
                            '/quality', 'std_msgs/msg/String', ['{data: ', quality, ' ', fps, '}']]),
        # The window (-g) is a separate program, so if it crashes the simulation
        # keeps running.
        ExecuteProcess(cmd=['gz', 'sim', '-g'],
                       output='screen', condition=IfCondition(gui)),
        # Gazebo and ROS 2 speak different languages (gz.msgs vs ROS messages).
        # The bridge translates, one topic per line of bridge.yaml.
        Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen',
             parameters=[{'config_file': bridge, 'use_sim_time': True}]),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': robot_description,
                          # Use Gazebo's clock (/clock), not the wall clock,
                          # so every node agrees on "now" even when the
                          # simulation runs slower or is paused.
                          'use_sim_time': True}]),
        # Reads the model from /robot_description and spawns it in the world.
        # The world name inside the .sdf must match its file name.
        # z = 0.075 drops it 1.5 cm so it settles on the floor (base_link is
        # 0.059 m above the wheel bottoms).
        Node(package='ros_gz_sim', executable='create', output='screen',
             arguments=['-world', world_name, '-name', 'ros2_car',
                        '-topic', 'robot_description', '-z', '0.075',
                        '-x', LaunchConfiguration('x'), '-y', LaunchConfiguration('y'),
                        '-Y', LaunchConfiguration('yaw')]),
        # EKF: blends wheels (/odom) and IMU into /odometry/filtered and the
        # odom -> base_link transform. See config/ekf.yaml.
        Node(package='robot_localization', executable='ekf_node', name='ekf_filter_node',
             output='screen', parameters=[ekf]),
        # RViz shows what ROS 2 receives: lidar dots, camera picture, the car.
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz_config],
             parameters=[{'use_sim_time': True}], condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
