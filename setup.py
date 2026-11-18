import os
from glob import glob

from setuptools import setup

package_name = 'inout_sim'


def tree(src):
    out = []
    for root, _, files in os.walk(src):
        out.append((os.path.join('share', package_name, root), [os.path.join(root, f) for f in files]))
    return out


setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml') + glob('config/*.txt') + glob('config/*.npz')),
        ('share/' + package_name + '/worlds', glob('worlds/*.sdf')),
    ] + tree('models'),
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Miguel Ángel de Miguel',
    maintainer_email='miguelangel.demiguel@urjc.es',
    description='Gazebo indoor/outdoor scenarios with a GNSS emulator fitted to real receivers',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'gnss_emulator = inout_sim.gnss_emulator:main',
        'odom_noise = inout_sim.odom_noise:main',
        'uwb_emulator = inout_sim.uwb_emulator:main',
        'route_follower = inout_sim.route_follower:main',
        'trajectory_player = inout_sim.trajectory_player:main',
        'world_gen = inout_sim.world_gen:main',
    ]},
)
