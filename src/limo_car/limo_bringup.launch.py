"""LIMO Pro 실차 드라이버(URDF, Ackermann 베이스, YDLIDAR, EKF)를 한 번에 켤 때 사용"""
# 실행: ros2 launch ~/Documents/limo_pro_real/src/limo_car/limo_bringup.launch.py
# (먼저 ROS_DOMAIN_ID·ROS_LOCALHOST_ONLY export, /opt/ros/humble 와 ~/wego_ws/install 의 setup.bash source)
# 베이스는 범용 limo_base 대신 Ackermann 전용 launch 를 쓴다: 범용은 Ackermann 모드에서 odom 이 안 나온다.
import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, LogInfo
from launch.launch_description_sources import PythonLaunchDescriptionSource

# (패키지, 그 패키지의 launch 파일, 하는 일) — 로봇 워크스페이스에 있는 것을 고치지 않고 그대로 불러온다
PARTS = (
    ('limo_description', 'load_urdf.launch.py', 'URDF → robot_state_publisher (차체·LiDAR 고정 TF)'),
    ('limo_base', 'limo_base_ackerman.launch.py', '베이스: /limo/ack_cmd 받아 구동, /odom /imu /limo_status 발행'),
    ('ydlidar_ros2_driver', 'ydlidar.launch.py', 'LiDAR: /scan'),
    ('robot_localization', 'limo_ekf_launch.py', 'EKF: TF odom→base_link'),
)


def _launch_path(pkg, fname):
    """패키지 share/launch 안의 파일 경로. 없으면 무엇을 확인할지 알려 주는 오류."""
    try:
        share = get_package_share_directory(pkg)
    except PackageNotFoundError:
        raise RuntimeError(f'패키지 {pkg} 없음 → source ~/wego_ws/install/setup.bash 했는지 확인') from None
    path = os.path.join(share, 'launch', fname)
    if not os.path.isfile(path):
        raise RuntimeError(f'{path} 없음 → 로봇 워크스페이스의 {pkg} 버전 확인')
    return path


def generate_launch_description():
    env = os.environ
    actions = [LogInfo(msg=f"[limo_bringup] ROS_DOMAIN_ID={env.get('ROS_DOMAIN_ID', '(없음)')} "
                           f"ROS_LOCALHOST_ONLY={env.get('ROS_LOCALHOST_ONLY', '(없음)')}")]
    for pkg, fname, role in PARTS:
        actions.append(LogInfo(msg=f'[limo_bringup] {pkg}/{fname}: {role}'))
        actions.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(_launch_path(pkg, fname))))
    return LaunchDescription(actions)
