"""Abre o RViz com o Lite 6 e a animação. Uso: ros2 launch ./rviz.launch.py [velocidade:=2.0]"""
import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

FOLDER = Path(__file__).resolve().parent


def generate_launch_description():
    meshes = (FOLDER / "rviz" / "malhas").as_uri()  # file:///... com espaços e acentos codificados
    urdf = (FOLDER / "rviz" / "lite6.urdf").read_text(encoding="utf-8").replace("PASTA_MALHAS", meshes)
    urdf = urdf.split("?>", 1)[1]  # retira a declaração XML

    return LaunchDescription([
        DeclareLaunchArgument("velocidade", default_value="1.0"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf}]),
        ExecuteProcess(
            cmd=[sys.executable, str(FOLDER / "animar_movimento.py"), "--ros-args", "-p",
                 ["velocidade:=", LaunchConfiguration("velocidade")]],
            output="screen",
        ),
        Node(package="rviz2", executable="rviz2",
             arguments=["-d", str(FOLDER / "rviz" / "lite6.rviz")], on_exit=Shutdown()),
    ])
