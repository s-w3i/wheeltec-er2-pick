#!/usr/bin/env python3
"""Launch the installed ROS pickup node in the already running tabletop twin."""
import argparse
import getpass
import os
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target')
    parser.add_argument('--record', type=Path, help='copy recorded images and decisions to a new host directory')
    args = parser.parse_args()
    env = os.environ.copy()
    if not env.get('GEMINI_API_KEY'):
        env['GEMINI_API_KEY'] = getpass.getpass('Gemini API key: ')
    container = env.get('TABLETOP_SIM_CONTAINER', 'wheeltec-tabletop')
    if args.record and args.record.exists():
        parser.error('--record requires a new host directory')
    cmd = ['docker','exec','-e','GEMINI_API_KEY',container,'bash','-c',
           'source /opt/ros/jazzy/setup.bash && source /tmp/er2_ws/install/setup.bash && '
           'exec ros2 launch wheeltec_er2_pick er2_pick.launch.py use_sim_time:=true "target:=$1"', '_',args.target]
    directory = None
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True) as child:
        for line in child.stdout:
            print(line, end='', flush=True)
            if 'Camera record: ' in line:
                directory = line.split('Camera record: ', 1)[1].strip()
        result = child.wait()
    if args.record and directory:
        subprocess.run(['docker', 'cp', f'{container}:{directory}', str(args.record)], check=True)
    return result


if __name__ == '__main__':
    raise SystemExit(main())
