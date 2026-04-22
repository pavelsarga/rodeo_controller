from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    ui_real = Node(
        package='rodeo_controller',
        executable='ui_real',
        name='ui_real',
        output='screen',
    )

    return LaunchDescription([ui_real])
