import pathlib
from setuptools import setup, find_packages

setup(
    name="tarware",
    version="2.0.0",
    description="Multi-Robot Warehouse environment for reinforcement learning",
    long_description_content_type="text/markdown",
    author="Garv Mundra",
    url="https://github.com/uoe-agents/task-assignment-robotic-warehouse",
    packages=find_packages(exclude=["docs"]),
    classifiers=[
        # Indicate who your project is intended for
        "Intended Audience :: Developers",
        "Programming Language :: Python :: 3.7",
    ],
    install_requires=[
        "numpy",
        "gymnasium",
        "pyglet<2",
        "networkx",
    ],
    extras_require={"test": ["pytest"]},
    include_package_data=True,
)
