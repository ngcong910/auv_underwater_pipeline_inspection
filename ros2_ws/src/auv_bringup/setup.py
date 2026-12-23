from glob import glob

from setuptools import find_packages, setup

package_name = 'auv_bringup'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', sorted(glob('config/*.yaml'))),
        ('share/' + package_name + '/launch', sorted(glob('launch/*.launch.py'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='AUV platform maintainers',
    maintainer_email='maintainer@example.com',
    description='Launch files and settings of the AUV platform',
    license='GPL-3.0-or-later',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'environment_node = auv_bringup.environment_node:main',
            'topic_check = auv_bringup.topic_check:main',
        ],
    },
)
