from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'auv_perception'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', sorted(glob('config/*.yaml'))),
        # README.md and every model the student has copied there
        ('share/' + package_name + '/weights',
         sorted(path for path in glob('weights/*') if os.path.isfile(path))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='AUV platform maintainers',
    maintainer_email='maintainer@example.com',
    description='Image input, model registry, dataset recorder and vision skeletons of the AUV',
    license='GPL-3.0-or-later',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'perception_node = auv_perception.perception_node:main',
            'dataset_recorder = auv_perception.dataset_recorder:main',
        ],
    },
)
