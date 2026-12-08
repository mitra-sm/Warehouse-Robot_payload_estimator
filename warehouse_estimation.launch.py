"""
Warehouse simulation + estimation pipeline in one launch.

  # test run with a known payload (benchmark gets the true mass)
  ros2 launch estimation_group_6_project warehouse_estimation.launch.py mass:=6.2

  # evaluation run with a random payload Uniform(2, 8) kg
  ros2 launch estimation_group_6_project warehouse_estimation.launch.py mode:=eval

Arguments
  mode            : 'test' (warehouse_test.launch.py, uses `mass`) or 'eval'
                    (warehouse.launch.py, random hidden mass)
  mass            : payload mass for mode:=test
  bonus           : also start the kinematics identification node
  output_dir      : where the benchmark writes CSV / JSON / PNG
  pipeline_delay  : wall-clock seconds to wait for Gazebo + controllers
                    before starting the estimation nodes
  x, y, yaw       : robot spawn pose

Parameters are loaded from config/params.yaml and then overridden by
config/estimation_overrides.yaml,
which records what this simulation actually publishes (beacon message type,
wheel joint order, tare mass convention).
"""
import os
import tempfile

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    GroupAction,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    TimerAction,
)
from launch.events import Shutdown
from launch.conditions import IfCondition, LaunchConfigurationEquals
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.ros_adapters import get_ros_node

# Nodes of the estimation . If any of them is already alive on this
# ROS domain (e.g. a previous run that was not stopped), a second pipeline
# would fight it over /wheel_effort_controller/commands and /mission/phase:
# the robot barely moves and the estimator ends in rls_fallback.
PIPELINE_NODES = ('ekf_node', 'parameter_estimator', 'mission_controller',
                  'benchmark', 'kinematics_id')


def generate_launch_description():
    sim_share = get_package_share_directory('estimation_group_6_project')
    est_pkg = 'estimation_group_6_project'
    est_share = get_package_share_directory(est_pkg)

    est_params = os.path.join(est_share, 'config', 'params.yaml')
    sim_overrides = os.path.join(sim_share, 'config', 'estimation_overrides.yaml')
    params = [est_params, sim_overrides]

    mode = LaunchConfiguration('mode')
    mass = LaunchConfiguration('mass')
    bonus = LaunchConfiguration('bonus')
    output_dir = LaunchConfiguration('output_dir')
    delay = LaunchConfiguration('pipeline_delay')
    spawn_args = {
        'x': LaunchConfiguration('x'),
        'y': LaunchConfiguration('y'),
        'yaw': LaunchConfiguration('yaw'),
        'headlight_mode': LaunchConfiguration('headlight_mode'),
    }

    args = [
        DeclareLaunchArgument('mode', default_value='test',
                              choices=['test', 'eval'],
                              description="'test' = known mass, 'eval' = random mass"),
        DeclareLaunchArgument('mass', default_value='3.0',
                              description='Payload mass [kg] (mode:=test only)'),
        DeclareLaunchArgument('bonus', default_value='true',
                              description='Start the kinematics_id node'),
        DeclareLaunchArgument('output_dir', default_value='~/estimation_results'),
        DeclareLaunchArgument('pipeline_delay', default_value='7.0',
                              description='Seconds before the estimation nodes start'),
        DeclareLaunchArgument('mass_estimator', default_value='rls_imu',
                              choices=['ols_imu', 'rls_imu', 'gls_enc', 'map_imu', 'mmse_imu'],
                              description='Estimate that drives the zone decision'),
        DeclareLaunchArgument('headlight_mode', default_value='progress',
                              choices=['progress', 'estimate'],
                              description='Headlight colour while estimating'),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('yaw', default_value='0.0'),
    ]

    # ---------------------------------------------------- simulation
    sim_test = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(sim_share, 'launch', 'warehouse_test.launch.py')),
        launch_arguments={'mass': mass, **spawn_args}.items(),
        condition=LaunchConfigurationEquals('mode', 'test'),
    )
    sim_eval = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(sim_share, 'launch', 'warehouse.launch.py')),
        launch_arguments=spawn_args.items(),
        condition=LaunchConfigurationEquals('mode', 'eval'),
    )

    # ---------------------------------------------------- estimation
    def start_graph_discovery(context):
        # Create the launch's ROS node now, so ROS discovery has run for
        # `pipeline_delay` seconds when make_pipeline checks the graph.
        get_ros_node(context)
        return []

    def make_pipeline(context):
        ros_node = get_ros_node(context)
        names = ros_node.get_node_names_and_namespaces()
        stale = sorted({n for n, _ in names if n in PIPELINE_NODES})
        # A second simulation on this domain (a Gazebo left running by an
        # earlier run, e.g. in a Docker container whose client was killed)
        # doubles every sensor stream: the IMU of the OTHER robot is fused with
        # ours, the mass fit sees two force/acceleration histories and reads
        # tens of kg, the heading offset is the other robot's spawn yaw.
        dup = {t: ros_node.count_publishers(t) for t in ('/imu/data', '/clock', '/joint_states')}
        dup = {t: n for t, n in dup.items() if n > 1}
        if dup:
            domain = os.environ.get('ROS_DOMAIN_ID', '0')
            msg = (
                '\n' + '=' * 72 + '\n'
                f'ERROR: another simulation is publishing on ROS_DOMAIN_ID={domain}\n'
                f'       (publishers: ' + ', '.join(f'{t} x{n}' for t, n in dup.items()) + ').\n'
                '       Two Gazebo instances feed the estimator two IMUs and two sets of\n'
                '       wheel efforts: the mass estimate comes out at tens of kg and the\n'
                '       heading is wrong. Stop the other simulation first: `pgrep -af\n'
                '       "ign gazebo"` (kill -INT <pid>), or in Docker `docker ps` and\n'
                '       `docker kill <id>`. Or start this run with another ROS_DOMAIN_ID.\n'
                '       Shutting down.\n'
                + '=' * 72)
            return [LogInfo(msg=msg),
                    EmitEvent(event=Shutdown(reason='another simulation is running'))]
        if stale:
            domain = os.environ.get('ROS_DOMAIN_ID', '0')
            msg = (
                '\n' + '=' * 72 + '\n'
                f'ERROR: an estimation pipeline is already running on ROS_DOMAIN_ID={domain}\n'
                f'       (nodes: {", ".join(stale)}).\n'
                '       Two pipelines fight over the wheel torques and /mission/phase:\n'
                '       the robot barely moves and the estimator ends in rls_fallback.\n'
                '       Stop the other run first (Ctrl-C in its terminal; list leftovers\n'
                '       with `pgrep -af estimation_group_6_project`), or start this run\n'
                '       with a different ROS_DOMAIN_ID. Shutting down.\n'
                + '=' * 72)
            return [LogInfo(msg=msg),
                    EmitEvent(event=Shutdown(reason='estimation pipeline already running'))]

        # Run-time values that params.yaml also sets under a node-specific key
        # (benchmark: true_mass / output_dir). Dicts and `-p` arguments become
        # `/**` wildcards, and rcl lets a node-specific YAML entry win over
        # them. So the values go into a node-keyed YAML file loaded last.
        out = os.path.expanduser(os.path.expandvars(output_dir.perform(context)))
        if mode.perform(context) == 'test':
            true_mass = float(mass.perform(context))
        else:
            # warehouse.launch.py draws the hidden Uniform(2, 8) kg mass when
            # it executes and leaves it in this launch configuration (and in
            # the environment); the benchmark only reports the error with it,
            # the estimator never sees it.
            raw = context.launch_configurations.get(
                'true_payload_mass', os.environ.get('WAREHOUSE_TRUE_PAYLOAD_MASS', 'nan'))
            try:
                true_mass = float(raw)
            except (TypeError, ValueError):
                true_mass = float('nan')
        run_params = {
            'benchmark': {'ros__parameters': {
                'true_mass': true_mass, 'output_dir': out}},
            'kinematics_id': {'ros__parameters': {
                'output_file': os.path.join(out, 'kinematics.json')}},
            'parameter_estimator': {'ros__parameters': {
                'data_file': os.path.join(out, 'calibration_data.npz'),
                'batch_estimator': LaunchConfiguration('mass_estimator').perform(context)}},
        }
        fd, run_yaml = tempfile.mkstemp(prefix='warehouse_estimation_', suffix='.yaml')
        with os.fdopen(fd, 'w') as f:
            yaml.safe_dump(run_params, f)
        p = params + [run_yaml]

        return [GroupAction([
            Node(package=est_pkg, executable='ekf_node', name='ekf_node',
                 parameters=p, output='screen'),
            Node(package=est_pkg, executable='parameter_estimator',
                 name='parameter_estimator', parameters=p, output='screen'),
            Node(package=est_pkg, executable='controller', name='mission_controller',
                 parameters=p, output='screen'),
            Node(package=est_pkg, executable='benchmark', name='benchmark',
                 parameters=p, output='screen'),
            Node(package=est_pkg, executable='kinematics_id', name='kinematics_id',
                 parameters=p, output='screen', condition=IfCondition(bonus)),
        ])]

    return LaunchDescription(args + [
        OpaqueFunction(function=start_graph_discovery),
        sim_test,
        sim_eval,
        TimerAction(period=delay, actions=[OpaqueFunction(function=make_pipeline)]),
    ])
