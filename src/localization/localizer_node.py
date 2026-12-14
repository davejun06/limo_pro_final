#!/usr/bin/env python3
"""지도 위 로봇 위치를 추정해 TF map→odom, /pf/pose 를 발행할 때 사용"""
import argparse
import math
import os
import sys
import time

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

for _d in ('common', 'limo_car'):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', _d))
import scan_match_filter as core  # noqa: E402
from vehicle_spec import add_args, load_profile, scan_valid  # noqa: E402
from sensor_hub import yaw_of  # noqa: E402
import terminal_view as ui  # noqa: E402

UPD_DIST, UPD_ANG, UPD_IDLE = 0.03, math.radians(2), 0.5   # 이만큼 움직였거나 이 시간(s)이 지나면 갱신
TF_SLACK = 0.2          # 스캔 시각 TF가 없으면 이 시간(s) 안의 최신 TF를 쓴다(로봇 EKF 30 Hz 지연)


def read_pgm(path):
    with open(path, 'rb') as f:
        if f.readline().strip() != b'P5':
            raise ValueError(f'{path}: P5 pgm 아님')
        line = f.readline()
        while line.startswith(b'#'):
            line = f.readline()
        w, h = map(int, line.split())
        f.readline()
        return np.frombuffer(f.read(), np.uint8).reshape(h, w)[::-1]     # 행 0 = 아래


def load_field(yml):
    m = yaml.safe_load(open(yml))
    img = read_pgm(os.path.join(os.path.dirname(yml), m['image']))
    return core.DistanceField(img < 50, float(m['resolution']), float(m['origin'][0]), float(m['origin'][1]),
                              free=img > 250)


def tf_xyth(t):
    return (t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation))


class SmLocalizer(Node):
    def __init__(self, prof, df, init, sim):
        super().__init__('localizer', parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', value=sim)])
        self.prof = prof
        self.fm, self.fo, self.fb = 'map', prof['frames']['odom'], prof['frames']['base']
        self.f = core.ScanMatchFilter(df, init)
        self.buf = Buffer()
        self.tfl = TransformListener(self.buf, self, spin_thread=False)
        self.tfb = TransformBroadcaster(self)
        self.pub = self.create_publisher(PoseWithCovarianceStamped, '/pf/pose', 10)
        self.create_subscription(LaserScan, prof['topics']['scan'], self.pending_add, qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, '/initialpose', self.on_init, 10)
        self.pending = []
        self.laser = None               # base 기준 라이다 자세
        self.last_odom = None           # 마지막 갱신 때 odom 자세
        self.last_t = None
        self.m2o = None
        self.nupd = 0
        self.t_proc = []
        self.last_state = None

    def pending_add(self, m):
        self.pending.append(m)

    def on_init(self, m):
        p = m.pose.pose
        x0 = (p.position.x, p.position.y, yaw_of(p.orientation))
        self.f.reset(x0, 0.15, math.radians(7), search=True)
        self.last_odom = None
        ui.event('LOC', f'재초기화 요청 ({x0[0]:.2f}, {x0[1]:.2f}, {math.degrees(x0[2]):.0f}°) → 주변 탐색')

    # ---------- 스캔 처리 ----------
    def odom_at(self, st):
        if self.buf.can_transform(self.fo, self.fb, st):
            return tf_xyth(self.buf.lookup_transform(self.fo, self.fb, st))
        try:
            tl = self.buf.lookup_transform(self.fo, self.fb, Time())
        except Exception:
            return None
        if abs((Time.from_msg(tl.header.stamp) - st).nanoseconds) < TF_SLACK * 1e9:
            return tf_xyth(tl)
        return None

    def process(self):
        keep = []
        for m in self.pending:
            st = Time.from_msg(m.header.stamp)
            if self.laser is None:
                try:
                    self.laser = tf_xyth(self.buf.lookup_transform(self.fb, m.header.frame_id, Time()))
                except Exception:
                    keep.append(m)
                    continue
            od = self.odom_at(st)
            if od is not None:
                self.step(m, np.array(od), st)
            elif (self.get_clock().now() - st).nanoseconds < 5e8:
                keep.append(m)
        self.pending = keep[-3:]

    def step(self, m, od, st):
        now = st.nanoseconds * 1e-9
        if self.last_odom is None:
            self.last_odom, self.last_t = od, now - UPD_IDLE
        u = core.relative(self.last_odom, od)
        moved = math.hypot(u[0], u[1]) > UPD_DIST or abs(u[2]) > UPD_ANG
        if moved or now - self.last_t >= UPD_IDLE or self.nupd == 0:
            t0 = time.perf_counter()
            self.f.predict(u)
            a, r = scan_valid(m, self.prof)
            if r.size >= 10:
                lx, ly, lt = self.laser
                pts = np.stack([lx + r * np.cos(a + lt), ly + r * np.sin(a + lt)], 1)
                state = self.f.update(pts)
                if state != self.last_state and (state != 'OK' or self.last_state not in (None, 'INIT')):
                    lvl = 'warn' if state in ('LOST', 'WEAK') else 'info'
                    ui.event('LOC', f'{self.last_state or "-"} → {state} (점수 {self.f.score:.2f})', lvl)
                self.last_state = state
            self.last_odom, self.last_t = od, now
            self.nupd += 1
            self.t_proc.append(time.perf_counter() - t0)
            # map→odom = est ∘ odom⁻¹
            e = self.f.x
            yo = e[2] - od[2]
            cy, sy = math.cos(yo), math.sin(yo)
            self.m2o = (e[0] - (cy * od[0] - sy * od[1]), e[1] - (sy * od[0] + cy * od[1]), yo)
        self.publish(m.header.stamp)

    def publish(self, stamp):
        if self.m2o is None:
            return
        x, y, th = self.m2o
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id, t.child_frame_id = self.fm, self.fo
        t.transform.translation.x, t.transform.translation.y = x, y
        t.transform.rotation.z, t.transform.rotation.w = math.sin(th / 2), math.cos(th / 2)
        self.tfb.sendTransform(t)
        p = PoseWithCovarianceStamped()
        p.header.stamp, p.header.frame_id = stamp, self.fm
        e, P = self.f.x, self.f.P
        p.pose.pose.position.x, p.pose.pose.position.y = float(e[0]), float(e[1])
        p.pose.pose.orientation.z, p.pose.pose.orientation.w = math.sin(e[2] / 2), math.cos(e[2] / 2)
        cov = [0.0] * 36
        for i, a in enumerate((0, 1, 5)):          # (x, y, yaw) → 6×6 자리
            for j, b in enumerate((0, 1, 5)):
                cov[a * 6 + b] = float(P[i, j])
        p.pose.covariance = cov
        self.pub.publish(p)

    def status(self):
        tp = 1000 * np.mean(self.t_proc[-20:]) if self.t_proc else 0
        return ui.loc_status(self.f.x, self.f.spread(), self.f.score, self.nupd, tp,
                             extra=f'k {self.f.k:.3f} {self.last_state or "-"}')


def spin(n):
    t_log = time.time()
    while rclpy.ok():
        rclpy.spin_once(n, timeout_sec=0.01)
        n.process()
        if time.time() - t_log > 2.0:
            t_log = time.time()
            print(n.status(), flush=True)


def start_pose(yml):
    """초기 자세: NAME_start.csv(raceline_builder.py 가 레이스라인을 만든 출발 자세) → NAME_traj.csv 마지막 줄 → (0, 0, 0).
    start.csv 가 _traj.csv 보다 오래됐으면(그 뒤에 다시 매핑) 쓰지 않는다."""
    stem = os.path.splitext(yml)[0]
    st, tr = stem + '_start.csv', stem + '_traj.csv'
    if os.path.exists(st) and (not os.path.exists(tr) or os.path.getmtime(st) >= os.path.getmtime(tr)):
        return list(np.loadtxt(st, delimiter=',', skiprows=1, ndmin=2)[-1][:3]), os.path.basename(st)
    if os.path.exists(st):
        ui.warn(f'{os.path.basename(st)} 가 {os.path.basename(tr)} 보다 오래됨(다시 매핑?) → 궤적 마지막 줄 사용. '
                'raceline_builder.py 를 다시 돌리면 맞춰진다')
    if os.path.exists(tr):
        return list(np.loadtxt(tr, delimiter=',', skiprows=1, ndmin=2)[-1][:3]), os.path.basename(tr) + ' 마지막 줄'
    return [0.0, 0.0, 0.0], '기본값(출발 파일 없음)'


def main():
    ap = add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument('--map', required=True)
    ap.add_argument('--init', nargs=3, type=float, default=None, metavar=('X', 'Y', 'YAW'))
    ap.add_argument('--sim', action='store_true')
    a = ap.parse_args()
    src = '--init'
    if a.init is None:
        a.init, src = start_pose(a.map)
    rclpy.init()
    n = SmLocalizer(load_profile(a.robot, a.calib), load_field(a.map), a.init, a.sim)
    ui.node('localizer', f'스캔매칭 · 지도 {a.map} · 초기 {tuple(round(v, 2) for v in a.init)} ({src})')
    try:
        spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
