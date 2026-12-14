#!/usr/bin/env python3
"""차량 프로파일 읽기, 주행 명령 발행, LiDAR 점 거르기에 사용"""
import math
import os
import sys

import yaml

PROFILE_DIR = os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', 'config', 'robots'))


# ---------------------------------------------------------------- 프로파일
def _resolve(ref):
    """yaml 경로 또는 config/robots 안의 이름 → 실제 파일 경로."""
    if os.path.isfile(ref):
        return ref
    fname = ref if ref.endswith('.yaml') else f'{ref}.yaml'
    cand = os.path.join(PROFILE_DIR, fname)
    if os.path.isfile(cand):
        return cand
    known = [f[:-len('.yaml')] for f in sorted(os.listdir(PROFILE_DIR))
             if f.endswith('.yaml') and not f.startswith('calib')]
    raise FileNotFoundError(f'프로파일 없음: {ref} (가능: {", ".join(known)})')


def _read(ref):
    with open(_resolve(ref)) as f:
        return yaml.safe_load(f) or {}


def _overlay(base, patch):
    """patch 에 적힌 키만 base 위에 덮어쓴 새 dict(하위 dict 는 키 단위로 합침). 입력은 바꾸지 않는다."""
    merged = dict(base)
    for key, val in (patch or {}).items():
        old = merged.get(key)
        merged[key] = _overlay(old, val) if isinstance(old, dict) and isinstance(val, dict) else val
    return merged


def load_profile(name, calib=None):
    prof = _read(name)
    return _overlay(prof, _read(calib)) if calib else prof


def add_args(parser):
    parser.add_argument('--robot', required=True, help='limo1 | limo_pro | 프로파일 yaml 경로')
    parser.add_argument('--calib', default=None, help='로봇별 보정 yaml (선택)')
    return parser


# ---------------------------------------------------------------- 명령
def _clip(x, lim):
    return min(lim, max(-lim, x))


def _ackermann_msg():
    from ackermann_msgs.msg import AckermannDrive

    def fill(v, steer, wheelbase):
        m = AckermannDrive()
        m.speed = v
        m.steering_angle = steer
        return m
    return AckermannDrive, fill


def _twist_msg():
    from geometry_msgs.msg import Twist

    def fill(v, steer, wheelbase):
        # LIMO1 드라이버는 회전반경을 v/ω 로 정하므로 ω = v·tan(δ)/L 로 보낸다(정지 중엔 조향 불가)
        m = Twist()
        m.linear.x = v
        m.angular.z = v * math.tan(steer) / wheelbase
        return m
    return Twist, fill


_MSG_KINDS = {'ackermann': _ackermann_msg, 'twist': _twist_msg}


class CmdSender:
    """(원하는 속도 m/s, 원하는 중심 조향각 rad, + = 좌) → 보정·한계 적용 → 프로파일의 명령 토픽에 발행.

    보정 모델(프로파일 calib):
        실제 속도 = 명령 속도 × speed_scale
        실제 조향 = (명령 조향 − steer_trim) × steer_scale
    그래서 명령 = 원하는 값을 거꾸로 푼 값이고, 마지막에 command.speed_max / steer_max 로 자른다.
    """

    def __init__(self, node, prof, qos=10):
        self.prof = prof
        cmd = prof['command']
        cal = prof.get('calib') or {}
        self.kind = cmd['type']
        if self.kind not in _MSG_KINDS:
            raise ValueError(f'알 수 없는 command.type: {self.kind}')
        self.speed_max = float(cmd['speed_max'])
        self.steer_max = float(cmd['steer_max'])
        self.L = float(prof['vehicle']['wheelbase'])
        # 0 으로 적힌 배율은 나눗셈이 안 되므로 1 로 본다
        self.speed_scale = float(cal.get('speed_scale', 1.0)) or 1.0
        self.steer_scale = float(cal.get('steer_scale', 1.0)) or 1.0
        self.steer_trim = float(cal.get('steer_trim', 0.0))
        self._Msg, self._fill = _MSG_KINDS[self.kind]()
        self.pub = node.create_publisher(self._Msg, prof['topics']['cmd'], qos)
        self.last = (0.0, 0.0)          # 마지막으로 발행한 (속도 명령, 조향 명령)

    def raw(self, v, steer):
        """발행하지 않고 (속도 명령, 조향 명령)만 계산."""
        v_cmd = _clip(v / self.speed_scale, self.speed_max)
        s_cmd = _clip(steer / self.steer_scale + self.steer_trim, self.steer_max)
        return v_cmd, s_cmd

    def send(self, v, steer):
        v_cmd, s_cmd = self.raw(v, steer)
        self.pub.publish(self._fill(v_cmd, s_cmd, self.L))
        self.last = (v_cmd, s_cmd)

    def stop(self, n=5):
        for _ in range(n):
            self.send(0.0, 0.0)


# ---------------------------------------------------------------- LiDAR
def scan_valid(msg, prof):
    """LaserScan → 쓸 수 있는 점의 (각도 rad, 거리 m) 배열.

    버리는 점: inf·nan, 드라이버·프로파일 거리 범위 밖, 차체 사각형(+ self_margin) 안
    (넓은 각도에서 자기 바퀴·몸체가 찍힌다). 각도는 메시지의 angle_min·angle_increment 로 계산한다.
    """
    import numpy as np
    lid, veh = prof['lidar'], prof['vehicle']
    rng = np.asarray(msg.ranges, dtype=float)
    ang = msg.angle_min + msg.angle_increment * np.arange(rng.size)
    near = max(float(lid['range_min']), float(msg.range_min))
    far = min(float(lid['range_max']), float(msg.range_max))
    with np.errstate(invalid='ignore'):
        keep = np.isfinite(rng) & (rng >= near) & (rng <= far)
        # base_link 좌표에서 차체 사각형 안인지
        pad = float(lid.get('self_margin', 0.03))
        bx = float(lid.get('x_offset', 0.0)) + rng * np.cos(ang)
        by = rng * np.sin(ang)
        on_body = (np.abs(bx) <= veh['length'] / 2 + pad) & (np.abs(by) <= veh['width'] / 2 + pad)
    keep &= ~on_body
    return ang[keep], rng[keep]


if __name__ == '__main__':
    args = sys.argv[1:] + [None, None]
    print(yaml.safe_dump(load_profile(args[0] or 'limo_pro', args[1]), allow_unicode=True, sort_keys=False))
