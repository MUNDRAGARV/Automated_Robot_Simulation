from setuptools import find_packages, setup
from glob import glob
import os

package_name = 'warehouse_sim'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.json')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='garv',
    maintainer_email='mundragarv@gmail.com',
    description='Warehouse simulation package',
    license='MIT',
    entry_points={
        'console_scripts': [
            'env_node = warehouse_sim.env_node:main',
            'scheduler_node = warehouse_sim.scheduler_node:main',
            'path_planner = warehouse_sim.path_planner:main',
            'viewer_node = warehouse_sim.viewer_node:main',
            'robot_node = warehouse_sim.robot_node:main',
            'warehouse_viewer = warehouse_sim.warehouse_viewer:main',
            'rl_env = warehouse_sim.rl_env:main',
            'rl_trainer = warehouse_sim.rl_trainer:main',
            'dataLogger = warehouse_sim.dataLogger:main',
        ],
    },
)
