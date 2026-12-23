from glob import glob

from setuptools import find_packages, setup

package_name = 'auv_navigation'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='AUV platform maintainers',
    maintainer_email='maintainer@example.com',
    description='Navigation of the AUV: sensor input, mission states, skeletons for the student.',
    license='GPL-3.0-or-later',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'navigation_node = auv_navigation.navigation_node:main',
        ],
    },
)
