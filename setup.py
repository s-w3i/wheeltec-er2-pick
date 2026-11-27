from setuptools import setup

name = 'wheeltec_er2_pick'
setup(
    name=name, version='0.1.0', packages=[name],
    package_data={name: ['data/*']},
    data_files=[('share/ament_index/resource_index/packages', ['resource/' + name]),
                ('share/' + name, ['package.xml', 'README.md']),
                ('share/' + name + '/launch', ['launch/er2_pick.launch.py', 'launch/sam3_runtime.sh'])],
    install_requires=['setuptools'], tests_require=['pytest'], zip_safe=False,
    maintainer='usern', maintainer_email='usern@localhost.localdomain',
    description='Two-camera ER2 pickup through MoveIt.', license='LicenseRef-Unspecified',
    entry_points={'console_scripts': ['pick = wheeltec_er2_pick.er2_grasp:main']},
)
