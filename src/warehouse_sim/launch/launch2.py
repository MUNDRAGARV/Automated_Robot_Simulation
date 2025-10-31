from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch_ros.actions import Node
from launch.substitutions import LaunchConfiguration
import os

def generate_launch_description():
    # Number of robots
    num_robots = 3  # adjust as you wish
    layout_cfg = os.path.join(
        os.getenv('COLCON_PREFIX_PATH', '/'),  # fallback
        'share', 'warehouse_sim', 'config', 'layout.json'
    )

    # Get RL model path (user must export RL_MODEL_PATH before launch)
    rl_model_path = os.getenv("RL_MODEL_PATH", "src/warehouse_sim/warehouse_sim/rl_model/rl_model.keras")
    if rl_model_path == "":
        print("[WARN] RL_MODEL_PATH not set. Robots will fall back to heuristic control.")

    # Environment variable so all child nodes see it
    env_rl_model = SetEnvironmentVariable(name="RL_MODEL_PATH", value=rl_model_path)

    # Viewer node (visualization/simulation)
    viewer_node = Node(
        package='warehouse_sim',
        executable='viewer_node',
        name='viewer_node',
        output='screen',
        parameters=[{'layout_cfg': layout_cfg}],
    )

    # (Optional) Scheduler node (if you have one)
    scheduler_node = Node(
        package='warehouse_sim',
        executable='scheduler_node',
        name='scheduler_node',
        output='screen',
    )
    env_node = Node(
        package='warehouse_sim',
        executable='env_node',
        name='env_node',
        output='screen',
    )
    
    data_logger_node = Node(
        package='warehouse_sim',
        executable='dataLogger',
        name='dataLogger',
        output='screen',
    )


    # Robot nodes (each loads RL model if available)
    robot_nodes = []
    for i in range(num_robots):
        node = Node(
            package='warehouse_sim',
            executable='robot_node',
            name=f'robot_{i}',
            output='screen',
            parameters=[{'robot_id': i}],
            arguments=['--robot-id', str(i), '--model', rl_model_path],
            emulate_tty=True,
        )
        robot_nodes.append(node)

    ld = LaunchDescription()
    ld.add_action(env_rl_model)
    ld.add_action(viewer_node)
    ld.add_action(scheduler_node)
    ld.add_action(data_logger_node)
    ld.add_action(env_node)
    for rn in robot_nodes:
        ld.add_action(rn)

    return ld
# # launch.py

# from launch import LaunchDescription
# from launch_ros.actions import Node
# import json


# def generate_launch_description():
#     # Layout config
#     layout_cfg = {
#         "grid_size": 20,   # adjust based on your warehouse map
#         "num_robots": 3
#     }

#     # Simulation settings
#     config = {
#         "max_steps": 200,
#         "reward_goal": 10,
#         "reward_step": -0.1
#     }

#     # Define initial spawn positions for each robot
#     # e.g. starting corners or rows in your warehouse grid
#     spawn_positions = [
#         [1, 1],
#         [5, 1],
#         [10, 1]
#     ]

#     robot_nodes = []
#     for i in range(layout_cfg["num_robots"]):
#         robot_nodes.append(
#             Node(
#                 package="warehouse_sim",
#                 executable="robot_node",
#                 name=f"robot_{i}",
#                 output="screen",
#                 arguments=[
#                     str(i),
#                     json.dumps(spawn_positions[i]),
#                     json.dumps(layout_cfg),
#                     json.dumps(config)
#                 ]
#             )
#         )

#     # Add other nodes (viewer, scheduler, data logger, etc.)
#     viewer_node = Node(
#         package="warehouse_sim",
#         executable="warehouse_viewer",
#         name="viewer",
#         output="screen"
#     )

#     scheduler_node = Node(
#         package="warehouse_sim",
#         executable="scheduler_node",
#         name="scheduler",
#         output="screen"
#     )

#     data_logger = Node(
#         package="warehouse_sim",
#         executable="dataLogger",
#         name="Logger",
#         output="screen"
#     )

#     return LaunchDescription(robot_nodes + [viewer_node, scheduler_node, data_logger])
