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

"""INOUT on urjc_campus_world: Gazebo with the URJC campus (default urjc_campus_scan.world: building 3 made
from the real robot's lidar scans) and the Summit XL of easynav_playground_summit (ros2_control, TF,
Helios 16P LiDAR on /front_laser/points, IMU on /imu/data, ground truth on /ground_truth), the URJC
robot's GNSS (gnss_emulator, profile urjc_data on the world's environment grid: /gps/urjc_data/fix) and the
route follower, which starts once the controllers are up; the simulation shuts down when the route is done.

    ros2 launch inout_sim campus_summit.launch.py [route:=<yaml>] [speed:=0.6] [gui:=true] [bag:=<path>]
"""

import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction,
                            RegisterEventHandler, SetEnvironmentVariable)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

TOPICS = ['/front_laser/points', '/imu/data', '/robotnik_base_control/odom', '/tf', '/tf_static',
          '/ground_truth', '/gps/fix', '/gps/urjc_data/fix', '/gps/urjc_data/emulator', '/joint_states', '/clock']
ANTENNA = [-0.24, 0.095, 0.383]      # base_footprint -> gps_link of the URJC robot


def generate(context):
    arg = lambda n: LaunchConfiguration(n).perform(context)
    share = get_package_share_directory('inout_sim')
    world_pkg = get_package_share_directory('urjc_campus_world')
    summit = get_package_share_directory('easynav_playground_summit_description')
    summit_worlds = get_package_share_directory('easynav_playground_summit_worlds')
    route = arg('route') or os.path.join(share, 'config', 'urjc_campus_scan_gi1_route.yaml')
    x, y, yaw = yaml.safe_load(open(route))['start']
    world = arg('world')
    seed = int(arg('seed'))
    resources = [os.path.join(world_pkg, 'models')] + [
        os.path.join(get_package_share_directory(p), 'models')
        for p in ('urjc_building_3_world', 'urjc_trains_world', 'easynav_playground_summit_worlds')]
    sim_time = {'use_sim_time': True}
    actions = [
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', ':'.join(
            resources + [os.environ.get('GZ_SIM_RESOURCE_PATH', '')])),
        SetEnvironmentVariable('GZ_SIM_SYSTEM_PLUGIN_PATH', ':'.join(
            [os.environ.get('GZ_SIM_SYSTEM_PLUGIN_PATH', ''), os.environ.get('LD_LIBRARY_PATH', '')])),
        ExecuteProcess(cmd=['gz', 'sim', '-s', '-r', '--headless-rendering',
                            os.path.join(world_pkg, 'worlds', world)], output='log'),
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='log',
             parameters=[sim_time, {'publish_frequency': 100.0, 'robot_description': ParameterValue(
                 Command(['xacro ', os.path.join(summit, 'urdf', 'summit_xl.urdf.xacro')]), value_type=str)}]),
        Node(package='ros_gz_sim', executable='create', output='log',
             arguments=['-name', 'summit_xl', '-topic', 'robot_description', '-x', str(x), '-y', str(y),
                        '-z', '0.3', '-Y', str(yaw)]),
        Node(package='ros_gz_bridge', executable='parameter_bridge', output='log',
             parameters=[sim_time, {'config_file': os.path.join(summit_worlds, 'config', 'bridge', 'summit_bridge.yaml')}]),
        Node(package='twist_stamper', executable='twist_stamper', output='log', parameters=[sim_time],
             remappings=[('cmd_vel_in', '/cmd_vel'), ('cmd_vel_out', '/robotnik_base_control/cmd_vel')]),
    ]
    if arg('gui') == 'true':
        actions.append(ExecuteProcess(cmd=['gz', 'sim', '-g'], output='log'))
    if arg('gnss') == 'true':
        actions.append(Node(
            package='inout_sim', executable='gnss_emulator', name='gnss_emulator_urjc_data', output='log',
            parameters=[sim_time, {
                'profile': 'urjc_data', 'seed': seed * 10, 'antenna': ANTENNA,
                'fix_topic': '/gps/urjc_data/fix', 'debug_topic': '/gps/urjc_data/emulator',
                'profiles_file': os.path.join(share, 'config', 'gnss_profiles.yaml'),
                'regions_file': os.path.join(share, 'config', arg('gnss_regions'))}],
            remappings=[('/ground_truth/odom', '/ground_truth')]))
    # the spawner ends once the controllers are active (the campus takes a while to load): then drive
    spawner = Node(package='controller_manager', executable='spawner', output='log',
                   arguments=['--param-file', os.path.join(summit, 'config', 'summit_controllers.yaml'),
                              '--controller-manager-timeout', '300', 'joint_state_broadcaster', 'robotnik_base_control'])
    follower = Node(package='inout_sim', executable='route_follower', output='screen',
                    parameters=[sim_time, {'speed': float(arg('speed')), 'route_file': route}],
                    remappings=[('/ground_truth/odom', '/ground_truth')])
    actions += [spawner,
                RegisterEventHandler(OnProcessExit(target_action=spawner, on_exit=[follower])),
                RegisterEventHandler(OnProcessExit(target_action=follower, on_exit=[
                    EmitEvent(event=Shutdown(reason='route completed'))]))]
    if arg('bag'):
        actions.append(ExecuteProcess(
            cmd=['ros2', 'bag', 'record', '-s', 'sqlite3', '--use-sim-time', '-o', arg('bag'), '--topics'] + TOPICS,
            output='log'))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='urjc_campus_scan.world',
                              description='world of urjc_campus_world (urjc_campus.world: the modelled building 3)'),
        DeclareLaunchArgument('route', default_value='',
                              description='route file (default: config/urjc_campus_scan_gi1_route.yaml)'),
        DeclareLaunchArgument('speed', default_value='0.6', description='robot speed (m/s)'),
        DeclareLaunchArgument('gnss', default_value='true', description='run the GNSS emulator'),
        DeclareLaunchArgument('gnss_regions', default_value='urjc_campus_scan_regions.yaml',
                              description="the world's GNSS environment (inout_sim/config)"),
        DeclareLaunchArgument('seed', default_value='1'),
        DeclareLaunchArgument('gui', default_value='false', description='Gazebo GUI'),
        DeclareLaunchArgument('bag', default_value='', description='bag to record (empty: none)'),
        OpaqueFunction(function=generate),
    ])
