from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch.conditions import IfCondition



def generate_launch_description():
    teleop_arg = DeclareLaunchArgument('teleop', default_value='false',
                                        description='Enable joystick teleoperation')
    
    ui = Node(
        package='rodeo_controller',
        executable='ui',
        name='ui',
        respawn=False,
        output='screen',
        parameters=[{
        }]
    )

    policy_teleop_node = Node(
        package='rodeo_controller',
        executable='policy_teleop',
        name='PolicyTeleopNode',
        output='screen',
        condition=IfCondition(LaunchConfiguration('teleop'))
    )   

    return LaunchDescription([
        ui,
        policy_teleop_node,
    ])