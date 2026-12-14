#!/usr/bin/env python3
"""LiDAR 로 실제 속도를 재서 speed_scale·odom_scale 을 구할 때 사용"""
import argparse
import time

import numpy as np

import sensor_hub as rc
from vehicle_spec import add_args

FRONT_DEG = 3.0          # 정면 거리로 볼 각도 범위 ±deg
TICK = 0.05              # 명령 주기 s
MIN_STEADY = 5           # 정속 구간 최소 스캔 수


def parse():
    ap = add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument('--speed', type=float, default=0.3)
    ap.add_argument('--dist', type=float, default=1.5, help='주행 거리 m')
    ap.add_argument('--stop', type=float, default=0.5, help='정면 이 거리 안이면 정지 m')
    return ap.parse_args()


def front_baseline(node, sec=1.0):
    """정지 상태에서 sec 초 동안 정면 거리 중앙값. 정면에 점이 없으면 None."""
    seen = []
    node.cb['scan'] = lambda _m: seen.append(node.front_range(FRONT_DEG))
    node.spin_for(sec)
    node.cb.pop('scan', None)
    seen = [d for d in seen if d is not None]
    return float(np.median(seen)) if seen else None


def run_straight(node, a, d0):
    """직진하며 스캔마다 (경과 s, 정면 거리, odom 속도)를 기록해 배열로 돌려준다."""
    rows = []
    t0 = time.monotonic()
    node.cb['scan'] = lambda _m: rows.append(
        (time.monotonic() - t0, node.front_range(FRONT_DEG), rc.odom_speed(node.msgs['odom'])))

    def tick():
        d = node.front_range(FRONT_DEG)
        if d is not None and (d < a.stop or d < d0 - a.dist):
            return False                     # 목표 거리 도달 또는 너무 가까움
        node.cmd.send(a.speed, 0.0)
        return True

    limit = a.dist / max(a.speed, 0.05) * 2.0 + 2.0
    node.spin_for(limit, every=TICK, fn=tick)
    node.cmd.stop()
    node.spin_for(1.0)                       # 멈추는 동안 기록 마저 받기
    node.cb.pop('scan', None)
    return np.array([r for r in rows if r[1] is not None], dtype=float).reshape(-1, 3)


def first_time(t, mask):
    idx = np.flatnonzero(mask)
    return float(t[idx[0]]) if idx.size else float('nan')


def report(node, a, d0, log):
    if len(log) < 8:
        print('기록 부족 → 실패')
        return
    t, dist, v_odom = log.T
    lag_lidar = first_time(t, d0 - dist > 0.02)       # LiDAR 로 2 cm 이상 다가간 첫 시각
    lag_odom = first_time(t, v_odom > 0.05)
    # 정속 구간: LiDAR 로 움직임을 본 뒤 1 s 이후, odom 속도가 목표의 절반 이상
    t_go = lag_lidar if np.isfinite(lag_lidar) else 0.0
    steady = (t > t_go + 1.0) & (v_odom > 0.5 * a.speed)
    n = int(steady.sum())
    if n < MIN_STEADY:
        if not np.isfinite(lag_odom):
            print('odom 속도가 0 → 차가 안 움직임 (SWB, 배터리, 다른 명령 발행자 확인)')
        else:
            print('정속 구간이 짧다 → --dist 늘려서 다시')
        return
    v_true = -float(np.polyfit(t[steady], dist[steady], 1)[0])    # 벽까지 거리가 줄어드는 속도
    v_od = float(np.mean(v_odom[steady]))
    v_cmd = node.cmd.raw(a.speed, 0.0)[0]
    print(f'\n결과 (정속 {n}스캔):')
    print(f'  명령 {v_cmd:.3f} m/s → 실제(라이다) {v_true:.3f} m/s, odom {v_od:.3f} m/s')
    print(f'  반응 지연: odom {lag_odom:.2f} s, 라이다 {lag_lidar:.2f} s (라이다는 스캔 주기만큼 늦게 잡힘)')
    print(f'  총 이동: 라이다 {d0 - dist[-1]:.2f} m')
    print(f'  → calib.speed_scale: {v_true / v_cmd:.3f}   calib.odom_scale: {v_true / v_od:.3f}')


def main():
    a = parse()
    node = rc.start('calib_speed', a, want=('scan', 'odom', 'status'), cmd=True)
    try:
        missing = node.wait_for(['scan', 'odom'])
        if missing:
            print(f'수신 안 됨: {missing} → 중단')
            return
        print(rc.control_mode_note(node))
        others = rc.other_cmd_publishers(node)
        if others:
            print(f"{node.prof['topics']['cmd']} 에 다른 발행자 {others}개 (drive_node 등) → 끄고 다시")
            return
        d0 = front_baseline(node)
        if d0 is None:
            print(f'정면(±{FRONT_DEG:.0f}°)에 유효 점 없음 → 벽을 정면에 두고 다시')
            return
        if d0 - a.dist < a.stop:
            print(f'정면 {d0:.2f} m: 주행 {a.dist} m 하기엔 가깝다 → 더 뒤에서 시작하거나 --dist 줄이기')
            return
        print(f'정면 {d0:.2f} m, {a.speed} m/s로 {a.dist} m 주행', flush=True)
        report(node, a, d0, run_straight(node, a, d0))
    except KeyboardInterrupt:
        print('\nCtrl+C → 정지')
    finally:
        rc.finish(node)


if __name__ == '__main__':
    main()
