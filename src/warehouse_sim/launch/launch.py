from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='warehouse_sim',
            executable='env_node',
            name='env'
        ),
        Node(
            package='warehouse_sim',
            executable='scheduler_node',
            name='scheduler'
        ),
        Node(
            package='warehouse_sim',
            executable='warehouse_viewer',
            name='viewer'
        ),
        Node(
            package='warehouse_sim',
            executable='robot_node',
            name='robot_node1',
            parameters=[{'robot_id': 1}]
        ),
        Node(
            package='warehouse_sim',
            executable='robot_node',
            name='robot_node2',
            parameters=[{'robot_id': 2}]
        )
    ])
