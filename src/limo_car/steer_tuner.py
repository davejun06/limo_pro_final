#!/usr/bin/env python3
"""IMU 로 실제 조향을 재서 steer_trim·steer_scale 을 구할 때 사용"""
import argparse
import math

import numpy as np

import sensor_hub as rc
from vehicle_spec import add_args

TICK = 0.05             # 명령 주기 s
SETTLE = 1.0            # 출발 후 이 시간 동안은 기록하지 않음(가속·조향 과도 구간) s
STOP_DIST = 0.35        # 정면 이 거리 안이면 정지 m
STOP_DEG = 20.0
MIN_SPEED = 0.05        # 이보다 느리면 곡률을 못 잼 m/s


def parse():
    ap = add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument('--mode', choices=['straight', 'circle'], required=True)
    ap.add_argument('--speed', type=float, default=0.3)
    ap.add_argument('--steer', type=float, default=0.3, help='circle: 시험 조향각 rad')
    ap.add_argument('--dist', type=float, default=2.0, help='straight: 주행 거리 m')
    ap.add_argument('--time', type=float, default=7.0, help='circle: 방향별 주행 시간 s')
    return ap.parse_args()


def gyro_bias(node, sec=2.0):
    """정지 상태 IMU z 각속도 평균(편향)."""
    vals = []
    node.cb['imu'] = lambda m: vals.append(m.angular_velocity.z)
    node.spin_for(sec)
    node.cb.pop('imu', None)
    return float(np.mean(vals)) if vals else 0.0


class Sample:
    """한 번의 정속 주행 기록: IMU ω, odom 속도."""

    def __init__(self):
        self.gyro = []
        self.speed = []
        self.blocked = False


def drive(node, v, steer, sec):
    """(v, steer) 명령으로 sec 초 주행. SETTLE 이후 ω·v 를 모은다. 앞이 막히면 blocked."""
    s = Sample()
    elapsed = [0.0]

    def tick():
        elapsed[0] += TICK
        d = node.front_range(STOP_DEG)
        if d is not None and d < STOP_DIST:
            print(f'  ! 앞 {d:.2f} m → 정지', flush=True)
            s.blocked = True
            return False
        node.cmd.send(v, steer)
        if elapsed[0] >= SETTLE:
            if 'imu' in node.msgs:
                s.gyro.append(node.msgs['imu'].angular_velocity.z)
            if 'odom' in node.msgs:
                s.speed.append(rc.odom_speed(node.msgs['odom']))
        return True

    node.spin_for(sec, every=TICK, fn=tick)
    node.cmd.stop()
    node.spin_for(1.0)
    return s


def measured_steer(node, s, bias):
    """기록 → (실제 중심 조향각 또는 None, ω, v)."""
    L = float(node.prof['vehicle']['wheelbase'])
    k_odom = float((node.prof.get('calib') or {}).get('odom_scale', 1.0))
    w = (float(np.mean(s.gyro)) if s.gyro else 0.0) - bias
    v = (float(np.mean(s.speed)) if s.speed else 0.0) * k_odom
    if abs(v) < MIN_SPEED:
        return None, w, v
    return math.atan(L * w / v), w, v


def straight(node, a, bias):
    cal = node.prof.get('calib') or {}
    trim = float(cal.get('steer_trim', 0.0))
    print(f'직진 {a.dist} m @ {a.speed} m/s (현재 steer_trim {trim:+.3f})', flush=True)
    s = drive(node, a.speed, 0.0, a.dist / max(a.speed, 0.05) + 1.0)
    d, w, v = measured_steer(node, s, bias)
    if d is None:
        print('속도가 거의 0 → 측정 실패 (SWB, 배터리 확인)')
        return
    # 명령 0 에서 실제 d 만큼 돌았다 → 명령을 d/scale 만큼 반대로 옮긴다
    new_trim = trim - d / float(cal.get('steer_scale', 1.0))
    side = '왼쪽' if d > 0 else '오른쪽'
    print(f'\n결과: ω={w:+.4f} rad/s, v={v:.3f} m/s → 직진 명령에서 실제 조향 {d:+.4f} rad ({side}으로 쏠림)')
    print(f'  → calib.steer_trim: {new_trim:+.4f}   (다시 돌려서 |실제 조향| < 0.005 이면 완료)')


def circle(node, a, bias):
    pts = {}
    for side, sign in (('좌', +1), ('우', -1)):
        want = sign * a.steer
        print(f'{side}회전 원: steer {want:+.2f} rad, {a.speed} m/s, {a.time:.0f} s', flush=True)
        s = drive(node, a.speed, want, a.time)
        if s.blocked:
            print('  중단됨(장애물) → 공간 넓은 곳에서 다시')
            return
        d, w, v = measured_steer(node, s, bias)
        if d is None:
            print('  속도 0 → 측정 실패')
            return
        sent = node.cmd.raw(a.speed, want)[1]          # 보정·한계 적용 후 실제로 보낸 조향 명령
        radius = abs(v / w) if abs(w) > 1e-3 else float('inf')
        pts[side] = (sent, d)
        print(f'  ω={w:+.3f} rad/s v={v:.3f} m/s → 반경 {radius:.2f} m, 실제 조향 {d:+.3f} rad (명령 {sent:+.3f})')
    # 실제 = 명령 × scale + δ0 : 좌·우 두 점을 지나는 직선
    (cl, dl), (cr, dr) = pts['좌'], pts['우']
    scale = (dl - dr) / (cl - cr)
    d0 = dl - scale * cl
    print(f'\n결과: steer_scale ≈ {scale:.3f} (좌 {dl / cl:.3f}, 우 {dr / cr:.3f}), 0점 치우침 {d0:+.4f} rad')
    # CmdSender 의 명령 = 원하는 값/scale + trim 이므로 trim = −δ0/scale
    print(f'  → calib.steer_scale: {scale:.3f}   calib.steer_trim: {-d0 / scale:+.4f}')
    print('  좌·우 배율 차이가 10 % 넘으면 기계적 비대칭 → 기록해 둘 것')
    L = float(node.prof['vehicle']['wheelbase'])
    print(f'  최소 회전반경(추정) ≈ {L / math.tan(abs(scale) * float(node.prof["command"]["steer_max"])):.2f} m')


def main():
    a = parse()
    node = rc.start('calib_steer', a, want=('scan', 'odom', 'imu', 'status'), cmd=True)
    try:
        missing = node.wait_for(['scan', 'odom', 'imu'])
        if missing:
            print(f'수신 안 됨: {missing} → 중단')
            return
        print(rc.control_mode_note(node))
        others = rc.other_cmd_publishers(node)
        if others:
            print(f"{node.prof['topics']['cmd']} 에 다른 발행자 {others}개 (drive_node 등) → 끄고 다시")
            return
        bias = gyro_bias(node)
        print(f'IMU 편향 {bias:+.4f} rad/s (정지 2 s)')
        (straight if a.mode == 'straight' else circle)(node, a, bias)
    except KeyboardInterrupt:
        print('\nCtrl+C → 정지')
    finally:
        rc.finish(node)


if __name__ == '__main__':
    main()
