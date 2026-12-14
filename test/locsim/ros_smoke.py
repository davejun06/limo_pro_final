"""localizer_node.py ROS 연기 시험: 가짜 로봇(/scan, TF) 발행 + map→odom 수신해 정답과 비교.
  python3 ros_smoke.py MAPDIR DURATION
"""
import math
import os
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformBroadcaster, TransformListener

import sim

mapdir, DUR = sys.argv[1], float(sys.argv[2])
occ, ox, oy, geo = sim.build_world()
ray = sim.Ray(occ, ox, oy)
res = 0.025
occm = sim.make_map(occ, ox, oy, res)
free = sim.free_mask(occm, ox, oy, res, geo)
img = np.full(occm.shape, 205, np.uint8)
img[free] = 254
img[occm] = 0
os.makedirs(mapdir, exist_ok=True)
with open(os.path.join(mapdir, 'duct.pgm'), 'wb') as f:
    f.write(b'P5\n%d %d\n255\n' % (img.shape[1], img.shape[0]))
    f.write(img[::-1].tobytes())
open(os.path.join(mapdir, 'duct.yaml'), 'w').write(
    f'image: duct.pgm\nresolution: {res}\norigin: [{ox}, {oy}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
t, X, Y, TH = sim.trajectory(geo, 1.0, 1)
rng = np.random.default_rng(5)
od = sim.wheel_odom(t, X, Y, TH, rng)
np.savetxt(os.path.join(mapdir, 'duct_traj.csv'), [[X[0], Y[0], TH[0]]], delimiter=',', header='x,y,yaw', comments='')
if len(sys.argv) > 3:
    print('map written')
    sys.exit(0)
ang = np.radians(-110) + np.arange(248) * np.radians(220) / 247


def q(th):
    return math.sin(th / 2), math.cos(th / 2)


class Fake(Node):
    def __init__(self):
        super().__init__('fake_robot')
        self.tfb = TransformBroadcaster(self)
        self.st = StaticTransformBroadcaster(self)
        s = TransformStamped()
        s.header.stamp = self.get_clock().now().to_msg()
        s.header.frame_id, s.child_frame_id = 'base_link', 'laser_link'
        s.transform.translation.x = 0.103
        s.transform.rotation.w = 1.0
        self.st.sendTransform(s)
        self.pub = self.create_publisher(LaserScan, '/scan', 10)
        self.ip = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        self.buf = Buffer()
        TransformListener(self.buf, self)
        self.t0 = time.time()
        self.k = 0
        self.log = []
        self.sent_init = False
        self.create_timer(0.02, self.tick)

    def tick(self):
        el = time.time() - self.t0
        k = min(int(el / 0.02), len(t) - 1)
        now = self.get_clock().now()
        tf = TransformStamped()
        tf.header.stamp = now.to_msg()
        tf.header.frame_id, tf.child_frame_id = 'odom', 'base_link'
        tf.transform.translation.x, tf.transform.translation.y = float(od[k, 0]), float(od[k, 1])
        tf.transform.rotation.z, tf.transform.rotation.w = q(od[k, 2])
        self.tfb.sendTransform(tf)
        if k % 5 == 0 and k != self.k:
            self.k = k
            gx, gy, gth = X[k], Y[k], TH[k]
            r = ray.cast(gx + 0.103 * math.cos(gth), gy + 0.103 * math.sin(gth), gth + ang)
            r = r + 0.015 * rng.standard_normal(r.size)
            m = LaserScan()
            m.header.stamp = now.to_msg()
            m.header.frame_id = 'laser_link'
            m.angle_min, m.angle_max = float(ang[0]), float(ang[-1])
            m.angle_increment = float(ang[1] - ang[0])
            m.range_min, m.range_max = 0.01, 64.0
            m.ranges = [float(v) if np.isfinite(v) else 0.0 for v in r]
            self.pub.publish(m)
            if el > 25 and not self.sent_init:
                self.sent_init = True
                p = PoseWithCovarianceStamped()
                p.header.frame_id = 'map'
                p.pose.pose.position.x, p.pose.pose.position.y = gx + 0.3, gy - 0.2
                p.pose.pose.orientation.z, p.pose.pose.orientation.w = q(gth + math.radians(10))
                self.ip.publish(p)
                print(f'[{el:.1f}s] /initialpose 보냄 (정답 +0.3, -0.2, +10°)', flush=True)
            try:
                m2o = self.buf.lookup_transform('map', 'odom', Time())
                a = m2o.transform
                th = 2 * math.atan2(a.rotation.z, a.rotation.w)
                ex = a.translation.x + math.cos(th) * od[k, 0] - math.sin(th) * od[k, 1]
                ey = a.translation.y + math.sin(th) * od[k, 0] + math.cos(th) * od[k, 1]
                eth = th + od[k, 2]
                self.log.append((el, math.hypot(ex - gx, ey - gy), math.degrees(sim.sm.wrap(eth - gth))))
            except Exception:
                pass


rclpy.init()
n = Fake()
try:
    while time.time() - n.t0 < DUR:
        rclpy.spin_once(n, timeout_sec=0.005)
finally:
    L = np.array(n.log)
    print(f'map→odom 수신 {len(L)}개 / 스캔 {int(DUR * 10)}개')
    for a, b in ((0, 25), (25, 27), (27, DUR)):
        m = (L[:, 0] >= a) & (L[:, 0] < b)
        if m.any():
            print(f'  {a:4.0f}~{b:4.0f}s  위치오차 평균 {L[m, 1].mean():.3f} 최대 {L[m, 1].max():.3f} m, 방향 최대 {np.abs(L[m, 2]).max():.1f}°')
    n.destroy_node()
    rclpy.try_shutdown()
