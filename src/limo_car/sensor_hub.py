#!/usr/bin/env python3
"""보정 스크립트의 센서 구독, 명령 발행, 안전 정지에 공통으로 사용"""
import math
import os
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions

from vehicle_spec import CmdSender, load_profile, scan_valid  # noqa: F401  (다른 스크립트가 여기서 가져감)

DEFAULT_WANT = ('scan', 'odom', 'imu', 'status')


# ---------------------------------------------------------------- 수학
def yaw_of(q):
    """쿼터니언 → z 축 회전각."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(a):
    """각도를 [-π, π) 로."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def odom_speed(m):
    """/odom 메시지 → 실제 전진 속도(m/s).

    LIMO Pro 드라이버는 한 주기 회전각 ω 로 (vx, vy) = R·(sin ω, 1 − cos ω), R = v/ω 를 낸다.
    이 벡터의 길이는 2R·sin(ω/2) 이므로 v = |(vx, vy)| · ω / (2·sin(ω/2)).
    vy 가 0(정상 드라이버)이거나 거의 직진이면 vx 를 그대로 쓴다. 부호는 vx 를 따른다.
    """
    tw = m.twist.twist
    vx, vy, w = tw.linear.x, tw.linear.y, abs(tw.angular.z)
    if abs(vy) < 1e-6 or w < 1e-3:
        return vx
    return math.copysign(math.hypot(vx, vy) * w / (2.0 * math.sin(w / 2.0)), vx)


# ---------------------------------------------------------------- 노드
def _topic_types():
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu, LaserScan
    table = {'scan': LaserScan, 'odom': Odometry, 'odom_filtered': Odometry, 'imu': Imu}
    try:
        from limo_msgs.msg import LimoStatus      # 로봇 워크스페이스에만 있음
        table['status'] = LimoStatus
    except ImportError:
        pass
    return table


class Rt(Node):
    """프로파일 topics 중 want 에 든 것을 구독해 최신 메시지·수신 시각을 보관한다."""

    def __init__(self, name, prof, want=DEFAULT_WANT, cmd=False):
        super().__init__(name)
        self.prof = prof
        self.msgs = {}
        self.stamps = {}
        self.cb = {}
        topics = prof['topics']
        types = _topic_types()
        for key in want:
            if key in types and topics.get(key):
                self.create_subscription(types[key], topics[key], self._receiver(key), qos_profile_sensor_data)
        self.cmd = CmdSender(self, prof) if cmd else None

    def _receiver(self, key):
        def on_msg(m):
            self.msgs[key] = m
            self.stamps.setdefault(key, []).append(time.monotonic())
            extra = self.cb.get(key)
            if extra is not None:
                extra(m)
        return on_msg

    def spin_for(self, sec, every=None, fn=None):
        """sec 초 동안 콜백을 처리하고, every 초 간격으로 fn() 을 부른다.
        fn 이 False 를 돌려주면 바로 멈추고 False, 끝까지 가면 True."""
        end = time.monotonic() + sec
        due = time.monotonic()
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.005)
            if every and time.monotonic() >= due:
                due += every
                if fn() is False:
                    return False
        return True

    def wait_for(self, keys, timeout=5.0):
        """keys 가 모두 한 번 이상 들어올 때까지(최대 timeout 초) 기다린 뒤 아직 안 온 키 목록을 돌려준다."""
        end = time.monotonic() + timeout
        missing = [k for k in keys if k not in self.msgs]
        while missing and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            missing = [k for k in keys if k not in self.msgs]
        return missing

    def front_range(self, half_deg=5.0):
        """정면 ±half_deg 안 유효 점 거리의 중앙값. 점이 없으면 None."""
        import numpy as np
        scan = self.msgs.get('scan')
        if scan is None:
            return None
        ang, rng = scan_valid(scan, self.prof)
        ahead = rng[np.abs(ang) <= math.radians(half_deg)]
        return float(np.median(ahead)) if ahead.size else None


def start(name, args, want=DEFAULT_WANT, cmd=False):
    """rclpy 시작 + 프로파일 로드 + Rt 노드 생성.
    Ctrl+C 는 rclpy 가 가로채지 않고 KeyboardInterrupt 로 올라오게 해서, 스크립트가 정지 명령을 보낼 수 있게 한다."""
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    prof = load_profile(args.robot, args.calib)
    node = Rt(name, prof, want, cmd)
    env = os.environ
    print(f"[{name}] robot={prof['name']} cmd={prof['topics']['cmd']} "
          f"ROS_LOCALHOST_ONLY={env.get('ROS_LOCALHOST_ONLY', '(없음)')} "
          f"ROS_DOMAIN_ID={env.get('ROS_DOMAIN_ID', '(없음)')}", flush=True)
    return node


def finish(node):
    """정지 명령을 여러 번 보낸 뒤 노드·rclpy 종료."""
    if node.cmd is not None:
        node.cmd.stop(10)
        node.spin_for(0.2)
    node.destroy_node()
    rclpy.try_shutdown()


def other_cmd_publishers(node, settle=1.0):
    """이 노드 말고 명령 토픽에 발행하는 노드 수(drive_node 등이 켜져 있으면 명령이 섞인다).
    발견(discovery)에 시간이 걸리므로 settle 초 동안 콜백을 돌린 뒤 센다."""
    node.spin_for(settle)
    total = node.count_publishers(node.prof['topics']['cmd'])
    return max(0, total - (1 if node.cmd is not None else 0))


def control_mode_note(node):
    """/limo_status 로 본 조종기 모드·배터리 안내 한 줄."""
    st = node.msgs.get('status')
    if st is None:
        return '(limo_status 없음)'
    return (f'control_mode={st.control_mode} motion_mode={st.motion_mode} 배터리={st.battery_voltage:.1f}V '
            '(코드로 움직이려면 조종기 SWB를 위로; 안 움직이면 이 값 확인)')
