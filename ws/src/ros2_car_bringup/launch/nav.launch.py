"""Start the simulation, find the car on the map, and let Nav2 drive it to a goal.

Same arguments as sim.launch.py: gui:=false hides Gazebo, rviz:=false hides RViz.
run:=, quality:= and the other arguments of sim.launch.py work here too; a run file also sets the driving and
turning speed of Nav2. scripts/patrol_route.py drives the patrol, scripts/patrol.sh in the repo does all of it.
It opens the pump room and its saved map; the car starts at the map origin,
facing +x, and AMCL knows that. Click "Nav2 Goal" in RViz at the spot you want.
Without RViz, from a terminal:
  ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
    "{pose: {header: {frame_id: map}, pose: {position: {x: 1.0, y: 0.0}, orientation: {w: 1.0}}}}"
"""
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def drivers(context):
    """The two nodes that move the car, with the speeds of the run file when there is one."""
    params = os.path.join(get_package_share_directory('ros2_car_bringup'), 'config', 'nav2_params.yaml')
    run = os.path.expanduser(LaunchConfiguration('run', default='').perform(context))
    controller, spin = {}, {}
    if run:
        with open(run) as f:
            drive = yaml.safe_load(f)['drive']
        controller = {'FollowPath.vx_max': drive['speed'], 'FollowPath.wz_max': drive['turn_speed']}
        spin = {'max_rotational_vel': drive['turn_speed']}
    return [
        # Controller: steers along the route, using the local costmap (window
        # around the car). Publishes the speed on /cmd_vel, like the keyboard did.
        Node(package='nav2_controller', executable='controller_server', name='controller_server',
             output='screen', parameters=[params, {'use_sim_time': True, **controller}]),
        # Recoveries for when the car is stuck: spin, back up, wait. The patrol uses the spin for its full turns.
        Node(package='nav2_behaviors', executable='behavior_server', name='behavior_server',
             output='screen', parameters=[params, {'use_sim_time': True, **spin}]),
    ]


def generate_launch_description():
    bringup = get_package_share_directory('ros2_car_bringup')
    params = os.path.join(bringup, 'config', 'nav2_params.yaml')
    rviz_config = os.path.join(bringup, 'rviz', 'nav.rviz')
    sim_time = {'use_sim_time': True}

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true',
                              description='false = no Gazebo window'),
        DeclareLaunchArgument('rviz', default_value='true',
                              description='false = no RViz window'),
        DeclareLaunchArgument('map', default_value='pump_room',
                              description='map file name in maps/, without .yaml'),
        # Gazebo + map_server + amcl, from step 203, in the pump room.
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(bringup, 'launch', 'localization.launch.py')),
            launch_arguments={'world': 'pump_room', 'map': LaunchConfiguration('map'),
                              'gui': LaunchConfiguration('gui'), 'rviz': 'false'}.items()),
        # Planner: draws the route on the global costmap (whole map).
        Node(package='nav2_planner', executable='planner_server', name='planner_server',
             output='screen', parameters=[params, sim_time]),
        OpaqueFunction(function=drivers),
        # The brain: receives the goal (/navigate_to_pose action, or /goal_pose
        # from the RViz "Nav2 Goal" button) and tells the others what to do.
        Node(package='nav2_bt_navigator', executable='bt_navigator', name='bt_navigator',
             output='screen', parameters=[params, sim_time]),
        # Same as in localization.launch.py: wakes the nodes up in order.
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_navigation', output='screen',
             parameters=[sim_time, {'autostart': True,
                                    'node_names': ['planner_server', 'controller_server',
                                                   'behavior_server', 'bt_navigator']}]),
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz_config],
             parameters=[sim_time],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
