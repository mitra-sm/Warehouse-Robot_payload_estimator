"""
Launch the simulation here (run the Gazebo world separately):

  ros2 launch estimation_group_6_project warehouse_test.launch.py mass:=6.2
  ros2 launch estimation_group_6_project full_pipeline.launch.py true_mass:=6.2

Arguments
  true_mass   : known payload mass for the benchmark (test launch only)
  bonus       : also start the kinematics identification node (default true)
  output_dir  : where benchmark CSV / JSON / PNG saves
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("estimation_group_6_project"),
                       "config", "params.yaml")
    true_mass = LaunchConfiguration("true_mass")
    bonus = LaunchConfiguration("bonus")
    out = LaunchConfiguration("output_dir")
    est = LaunchConfiguration("mass_estimator")
    pkg = "estimation_group_6_project"

    return LaunchDescription([
        DeclareLaunchArgument("true_mass", default_value="nan"),
        DeclareLaunchArgument("bonus", default_value="false"),
        DeclareLaunchArgument("output_dir", default_value="/tmp/estimation_results"),
        DeclareLaunchArgument("mass_estimator", default_value="rls_imu",
                              description="ols_imu | rls_imu | gls_enc | map_imu | mmse_imu"),
        Node(package=pkg, executable="ekf_node", name="ekf_node",
             parameters=[cfg], output="screen"),
        Node(package=pkg, executable="parameter_estimator", name="parameter_estimator",
             parameters=[cfg, {"data_file": [out, "/calibration_data.npz"], "batch_estimator": est}], output="screen"),
        Node(package=pkg, executable="controller", name="mission_controller",
             parameters=[cfg], output="screen"),
        Node(package=pkg, executable="benchmark", name="benchmark",
             parameters=[cfg, {"true_mass": true_mass, "output_dir": out}], output="screen"),
        Node(package=pkg, executable="kinematics_id", name="kinematics_id",
             parameters=[cfg, {"output_file": [out, "/kinematics.json"]}],
             output="screen", condition=IfCondition(bonus)),
    ])
