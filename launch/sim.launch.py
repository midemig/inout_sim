# Copyright 2026 Intelligent Robotics Lab
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""INOUT simulation: Gazebo (headless) with a world and the robot, the ROS bridge, the robot's
static transforms, noisy wheel odometry, the GNSS emulator and the route follower; optionally
records a bag. The simulation shuts down when the route is completed.

    ros2 launch inout_sim sim.launch.py world:=corridor profiles:=f9p,urjc,gq7 seed:=1 bag:=/path/to/bag

Each GNSS receiver profile (config/gnss_profiles.yaml) has its own emulator on the same trajectory:
/gps/<profile>/fix and /gps/<profile>/emulator (the error's components).
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction,
                            RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

TOPICS = ['/points', '/imu/data', '/odom', '/tf', '/tf_static', '/ground_truth/odom', '/clock']
# Sensor frames from base_footprint: inout_robot (worlds corridor, campus) and urjc_robot (worlds
# urjc_<route>: the Summit XL's LiDAR and GNSS antenna)
STATIC = {
    'inout_robot': [('base_link', '0', '0', '0.2'), ('lidar_link', '0.1', '0', '0.9'),
                    ('imu_link', '0', '0', '0.25'), ('gps_link', '0', '0', '1.0')],
    'urjc_robot': [('base_link', '0', '0', '0.2'), ('lidar_link', '-0.118', '0', '0.559'),
                   ('imu_link', '0', '0', '0.25'), ('gps_link', '-0.24', '0.095', '0.383')],
}


def generate(context):
    share = get_package_share_directory('inout_sim')
    world = LaunchConfiguration('world').perform(context)
    robot = 'urjc_robot' if world.startswith('urjc') else 'inout_robot'
    profiles = LaunchConfiguration('profiles').perform(context)
    profiles = (profiles or ('urjc_data' if robot == 'urjc_robot' else 'f9p,urjc,gq7')).split(',')
    antenna = [float(v) for v in next(s[1:] for s in STATIC[robot] if s[0] == 'gps_link')]
    seed = int(LaunchConfiguration('seed').perform(context))
    bag = LaunchConfiguration('bag').perform(context)
    speed = float(LaunchConfiguration('speed').perform(context))
    env = dict(os.environ, GZ_SIM_RESOURCE_PATH=os.path.join(share, 'models'))
    sim_time = {'use_sim_time': True}
    actions = [
        ExecuteProcess(cmd=['gz', 'sim', '-s', '-r', '--headless-rendering',
                            os.path.join(share, 'worlds', world + '.sdf')],
                       additional_env={'GZ_SIM_RESOURCE_PATH': env['GZ_SIM_RESOURCE_PATH']},
                       output='log'),
        Node(package='ros_gz_bridge', executable='parameter_bridge', output='log',
             parameters=[{'config_file': os.path.join(share, 'config', 'bridge.yaml')}]),
    ]
    for child, x, y, z in STATIC[robot]:
        actions.append(Node(package='tf2_ros', executable='static_transform_publisher',
                            output='log', parameters=[sim_time],
                            arguments=['--x', x, '--y', y, '--z', z,
                                       '--frame-id', 'base_footprint', '--child-frame-id', child]))
    actions += [
        Node(package='inout_sim', executable='odom_noise', output='log',
             parameters=[sim_time, {'seed': seed}]),
    ]
    # one emulator per receiver profile on the same trajectory: /gps/<profile>/fix
    topics = list(TOPICS)
    for k, profile in enumerate(profiles):
        topics += [f'/gps/{profile}/fix', f'/gps/{profile}/emulator']
        actions.append(Node(
            package='inout_sim', executable='gnss_emulator', name=f'gnss_emulator_{profile}',
            output='screen', parameters=[sim_time, {
                'profile': profile, 'seed': seed * 10 + k, 'antenna': antenna,
                'fix_topic': f'/gps/{profile}/fix', 'debug_topic': f'/gps/{profile}/emulator',
                'profiles_file': os.path.join(share, 'config', 'gnss_profiles.yaml'),
                'regions_file': os.path.join(share, 'config', world + '_regions.yaml')}]))
    if robot == 'urjc_robot':
        # the recorded trajectory, replayed (it also publishes the ground truth)
        follower = Node(package='inout_sim', executable='trajectory_player', output='screen',
                        parameters=[sim_time, {
                            'world': world, 'model': 'robot',
                            'trajectory_file': os.path.join(share, 'config', world + '_trajectory.txt')}])
    else:
        follower = Node(package='inout_sim', executable='route_follower', output='screen',
                        parameters=[sim_time, {
                            'speed': speed,
                            'route_file': os.path.join(share, 'config', world + '_route.yaml')}])
    actions += [follower, RegisterEventHandler(OnProcessExit(
        target_action=follower, on_exit=[EmitEvent(event=Shutdown(reason='route completed'))]))]
    if bag:
        actions.append(ExecuteProcess(
            cmd=['ros2', 'bag', 'record', '-s', 'sqlite3', '--use-sim-time', '-o', bag, '--topics'] + topics,
            output='log'))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='corridor',
                              description='corridor, campus or urjc_<route> (gi1 gi2 gb1 gc1 p00 p01 p02)'),
        DeclareLaunchArgument('profiles', default_value='',
                              description='GNSS receiver profiles to emulate: /gps/<profile>/fix'),
        DeclareLaunchArgument('seed', default_value='1'),
        DeclareLaunchArgument('bag', default_value='', description='bag to record (empty: none)'),
        DeclareLaunchArgument('speed', default_value='1.0', description='robot speed (m/s)'),
        OpaqueFunction(function=generate),
    ])
