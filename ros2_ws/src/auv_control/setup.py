from glob import glob

from setuptools import find_packages, setup

package_name = 'auv_control'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', sorted(glob('config/*.yaml'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='AUV platform maintainers',
    maintainer_email='maintainer@example.com',
    description='Thruster allocation, safety, teleoperation and controller skeletons of the AUV',
    license='GPL-3.0-or-later',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'control_node = auv_control.control_node:main',
            'keyboard_teleop = auv_control.keyboard_teleop:main',
            'thruster_test = auv_control.thruster_test:main',
        ],
    },
)
