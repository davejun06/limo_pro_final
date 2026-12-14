"""drive_node.py 폐루프 ROS 시험: 가짜 차량(/cmd_vel → 자전거 모델) + /scan·/odom·TF·/clock 발행.

  python3 ros_drive.py SCENARIO SEED DURATION
다른 터미널(같은 ROS_DOMAIN_ID):  python3 src/drive/drive_node.py --map test/plansim/map/duct.yaml \\
      --line test/plansim/map/duct_raceline.csv --go
결과: 완주 시간, 충돌 수, 장애물·벽 최소 여유.
"""
import math
import os
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

import plansim as ps

scn, seed, DUR = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
occ, ox, oy, geo = ps.world.build_world()
line = np.loadtxt(ps.LINE, delimiter=',', skiprows=1)
s_ = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.vstack([line, line[:1]]), axis=0).T))])
L = s_[-1]
obs = ps.place(scn, seed, line, L)
occ_w = occ.copy()
for o in obs:
    if o[0] == 'box':
        ps.rect_mask(occ_w, ox, oy, *o[1:])
ray = ps.world.Ray(occ_w, ox, oy)
Dwall = distance_transform_edt(~occ) * ps.world.FINE
oo = occ_w & ~occ
Dobs = distance_transform_edt(~oo) * ps.world.FINE if oo.any() else None
ang = np.radians(-110) + np.arange(248) * np.radians(220) / 247
kd = cKDTree(line)
bx = np.array([[u, w] for u in np.linspace(-ps.BODY_L / 2, ps.BODY_L / 2, 9) for w in (-ps.BODY_W / 2, ps.BODY_W / 2)])


def q(th):
    return math.sin(th / 2), math.cos(th / 2)


class Car(Node):
    def __init__(self):
        super().__init__('fake_car')
        self.clock = self.create_publisher(Clock, '/clock', 10)
        self.tfb = TransformBroadcaster(self)
        self.st = StaticTransformBroadcaster(self)
        self.scan = self.create_publisher(LaserScan, '/scan', 10)
        self.odom = self.create_publisher(Odometry, '/odom', 10)
        self.create_subscription(Twist, '/cmd_vel', self.on_cmd, 10)
        th0 = math.atan2(line[1, 1] - line[0, 1], line[1, 0] - line[0, 0])
        self.x, self.y, self.yaw, self.v, self.dl = line[0, 0], line[0, 1], th0, 0.0, 0.0
        self.t = 0.0
        self.cmd = (0.0, 0.0)
        self.q = []
        self.k = 0
        self.prog, self.last_i = 0.0, 0
        self.hits, self.in_hit, self.cw, self.co = 0, False, 9.0, 9.0
        self.lap = None
        self.rng = np.random.default_rng(seed)

    def on_cmd(self, m):
        self.cmd = (m.linear.x, m.angular.z)

    def stamp(self):
        from builtin_interfaces.msg import Time as T
        return T(sec=int(self.t), nanosec=int((self.t % 1) * 1e9))

    def step(self):
        dt = ps.DT
        vc, wc = self.cmd
        kc = wc / vc if abs(vc) > 1e-3 else 0.0
        self.q.append((self.t + ps.DELAY, vc, kc))
        while len(self.q) > 1 and self.q[1][0] <= self.t:
            self.q.pop(0)
        v_, k_ = (self.q[0][1], self.q[0][2]) if self.q[0][0] <= self.t else (0.0, 0.0)
        self.dl += (max(-ps.STEER_MAX, min(ps.STEER_MAX, math.atan(ps.WB * k_))) - self.dl) * min(1.0, dt / 0.08)
        self.v += max(-1.8 * dt, min(2.0 * dt, (v_ - self.v) * min(1.0, dt / 0.15)))
        # 자전거 모델은 후륜축 기준: (x, y) = 차 중심(base_link), 후륜축 = 0.10 m 뒤
        rx, ry = self.x - 0.10 * math.cos(self.yaw), self.y - 0.10 * math.sin(self.yaw)
        rx += self.v * math.cos(self.yaw) * dt
        ry += self.v * math.sin(self.yaw) * dt
        self.yaw += self.v * math.tan(self.dl) / ps.WB * dt
        self.x, self.y = rx + 0.10 * math.cos(self.yaw), ry + 0.10 * math.sin(self.yaw)
        self.t += dt
        st = self.stamp()
        self.clock.publish(Clock(clock=st))
        tf = TransformStamped()
        tf.header.stamp = st
        tf.header.frame_id, tf.child_frame_id = 'odom', 'base_link'
        tf.transform.translation.x, tf.transform.translation.y = float(self.x), float(self.y)
        tf.transform.rotation.z, tf.transform.rotation.w = q(self.yaw)
        self.tfb.sendTransform(tf)
        o = Odometry()
        o.header.stamp, o.header.frame_id = st, 'odom'
        o.twist.twist.linear.x = float(self.v)
        self.odom.publish(o)
        if self.k == 0:
            s = TransformStamped()
            s.header.stamp = st
            s.header.frame_id, s.child_frame_id = 'base_link', 'laser_link'
            s.transform.translation.x = ps.LX
            s.transform.rotation.w = 1.0
            self.st.sendTransform(s)
        if self.k % 5 == 0:
            lx, ly = self.x + ps.LX * math.cos(self.yaw), self.y + ps.LX * math.sin(self.yaw)
            r = ray.cast(lx, ly, self.yaw + ang) + 0.015 * self.rng.standard_normal(ang.size)
            m = LaserScan()
            m.header.stamp, m.header.frame_id = st, 'laser_link'
            m.angle_min, m.angle_max, m.angle_increment = float(ang[0]), float(ang[-1]), float(ang[1] - ang[0])
            m.range_min, m.range_max = 0.12, 8.0
            m.ranges = [float(v) if np.isfinite(v) and v < 8 else float('inf') for v in r]
            self.scan.publish(m)
        self.k += 1
        i = int(kd.query([self.x, self.y])[1])
        d = s_[i] - s_[self.last_i]
        d += L if d < -L / 2 else (-L if d > L / 2 else 0)
        self.prog += d
        self.last_i = i
        if self.prog >= L - 0.05 and self.lap is None:
            self.lap = self.t
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        B = np.stack([self.x + c * bx[:, 0] - s * bx[:, 1], self.y + s * bx[:, 0] + c * bx[:, 1]], 1)
        ii = ((B[:, 1] - oy) / ps.world.FINE).astype(int)
        jj = ((B[:, 0] - ox) / ps.world.FINE).astype(int)
        cw = float(Dwall[ii, jj].min())
        co = float(Dobs[ii, jj].min()) if Dobs is not None else 9.0
        self.cw, self.co = min(self.cw, cw), min(self.co, co)
        hit = min(cw, co) <= 0
        self.hits += hit and not self.in_hit
        self.in_hit = hit


rclpy.init()
n = Car()
t0 = time.time()
try:
    while n.t < DUR and n.lap is None:
        # 실시간 속도로 진행 (race_driver 계획 시간이 실제로 반영되게)
        while time.time() - t0 < n.t:
            rclpy.spin_once(n, timeout_sec=0.002)
        n.step()
        rclpy.spin_once(n, timeout_sec=0)
finally:
    lap = f'{n.lap:.1f}s' if n.lap else f'DNF({n.prog:.0f}m)'
    print(f'ROS {scn} s{seed}: 랩 {lap} 충돌 {n.hits} 여유 장애물 {n.co:.2f} 벽 {n.cw:.2f}', flush=True)
    n.destroy_node()
    rclpy.try_shutdown()
