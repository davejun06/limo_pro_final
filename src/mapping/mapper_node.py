#!/usr/bin/env python3
"""트랙을 한 바퀴 돌며 지도(NAME.pgm/.yaml)와 궤적(NAME_traj.csv)을 만들 때 사용"""
import argparse
import math
import os
import signal
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener

HERE = os.path.dirname(os.path.abspath(__file__))
for _d in ('common', 'limo_car'):
    sys.path.insert(0, os.path.join(HERE, '..', _d))
from vehicle_spec import add_args, load_profile, scan_valid  # noqa: E402
from sensor_hub import yaw_of  # noqa: E402
import pose_graph_slam as gs  # noqa: E402
import terminal_view as ui  # noqa: E402

WS = os.path.normpath(os.path.join(HERE, '..', '..'))
RES = gs.RES
MISS_LEN = gs.MISS_LEN
se2 = gs.se2
# ROS2 mapper 노드의 실시간 지도(log-odds 표시용)가 쓰는 값
L_FREE, L_OCC, L_MIN, L_MAX = -0.4, 0.9, -2.0, 3.5


class GraphMapper(Node):
    def __init__(self, prof, sim):
        super().__init__('graph_mapper', parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', value=sim)])
        self.prof = prof
        self.fo, self.fb = prof['frames']['odom'], prof['frames']['base']
        self.buf = Buffer()
        self.tfl = TransformListener(self.buf, self, spin_thread=False)
        self.slam = gs.GraphSLAM()
        # kf: (x, y, yaw(추가 당시 추정), 레이저 원점(base), 히트점(base), 미스 각(base)) — 원본 LoopMapper 와 같은 모양
        self.kf = []
        self.last = None            # 마지막 키프레임의 odom 자세(상태 줄용)
        self.nscan = 0
        self.lx = None
        self.pending = []
        self.ndrop = 0
        self.create_subscription(LaserScan, prof['topics']['scan'], self.on_scan, qos_profile_sensor_data)

    def on_scan(self, m):
        self.nscan += 1
        self.pending.append(m)

    def process(self):
        """보관 스캔 중 스캔 시각의 odom→base TF가 준비된 것 처리. 0.5 s 넘게 안 되면 버림."""
        keep = []
        for m in self.pending:
            st = Time.from_msg(m.header.stamp)
            if self.lx is None:
                try:
                    t = self.buf.lookup_transform(self.fb, m.header.frame_id, Time())
                    self.lx = (t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation))
                except Exception:
                    keep.append(m)
                    continue
            if self.buf.can_transform(self.fo, self.fb, st):
                self.add(m, self.buf.lookup_transform(self.fo, self.fb, st))
            elif (self.get_clock().now() - st).nanoseconds > 5e8:
                self.ndrop += 1
            else:
                keep.append(m)
        self.pending = keep

    def add(self, m, t):
        odom = (t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation))
        a, r = scan_valid(m, self.prof)
        lx, ly, lt = self.lx
        hits = np.stack([lx + r * np.cos(a + lt), ly + r * np.sin(a + lt)], 1)
        rr = np.asarray(m.ranges, float)
        aa = m.angle_min + m.angle_increment * np.arange(rr.size)
        miss = aa[~(np.isfinite(rr) & (rr > float(self.prof['lidar']['range_min'])))] + lt
        n_loop = self.slam.n_loop
        if self.slam.add(odom, (lx, ly), hits, miss):
            x = self.slam.g.x[-1]
            self.kf.append((x[0], x[1], x[2], (lx, ly), hits, miss))
            self.last = odom
            if self.slam.n_loop > n_loop:
                ui.info(f'루프 닫힘 #{self.slam.n_loop} · 키프레임 {len(self.kf)} · 주행 {self.slam.s:.1f} m')

    def poses(self):
        return self.slam.poses() if self.kf else np.zeros((0, 3))

    # ---------- 저장 ----------
    def save(self, base):
        if len(self.kf) < 5:
            ui.fail(f'키프레임 {len(self.kf)}개 — 저장 안 함 (스캔 {self.nscan}개 수신, TF odom→base_link 확인)')
            return
        self.slam.finish()
        P = self.poses()
        L = self.slam.s
        gap = math.hypot(P[-1, 0] - P[0, 0], P[-1, 1] - P[0, 1])
        ui.info(f'그래프 · 키프레임 {len(P)} · 주행 {L:.1f} m · 루프 {self.slam.n_loop}개 (기각 {self.slam.n_loop_rej}) · '
                f'스캔매칭 실패 {self.slam.n_sm_fail}')
        if self.slam.n_loop == 0:
            # ROS2 mapper 노드는 이 문구('보정 생략')를 보고 매핑을 계속한다
            ui.warn(f'루프 닫힘 없음 — 보정 생략(끝이 출발점에서 {gap:.1f} m). 출발점을 지나 1~2 m 더 달린 뒤 다시 저장')
        img, x0, y0, _, _ = self.slam.raster(P)
        ny = img.shape[0]
        img = img[::-1]                                     # pgm 은 위쪽 행이 먼저
        known = np.where(img != 205)
        r0, r1 = max(known[0].min() - 10, 0), min(known[0].max() + 10, ny)
        c0, c1 = max(known[1].min() - 10, 0), min(known[1].max() + 10, img.shape[1])
        img = img[r0:r1, c0:c1]
        ox, oy = x0 + c0 * RES, y0 + (ny - r1) * RES
        os.makedirs(os.path.dirname(base) or '.', exist_ok=True)
        with open(base + '.pgm', 'wb') as f:
            f.write(f'P5\n{img.shape[1]} {img.shape[0]}\n255\n'.encode())
            f.write(img.tobytes())
        with open(base + '.yaml', 'w') as f:
            f.write(f'image: {os.path.basename(base)}.pgm\nmode: trinary\nresolution: {RES}\n'
                    f'origin: [{ox:.3f}, {oy:.3f}, 0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')
        with open(base + '_traj.csv', 'w') as f:
            f.write('x,y,yaw\n')
            for x, y, t in P:
                f.write(f'{x:.4f},{y:.4f},{math.atan2(math.sin(t), math.cos(t)):.4f}\n')
        x, y, t = P[-1]
        ui.ok(f'지도 저장 {base}.yaml · {img.shape[1]}×{img.shape[0]} 칸 · 키프레임 {len(P)}개 · '
              f'출발 pose ({x:.2f}, {y:.2f}, {t:.2f})')


class LiveViz:
    """매핑 중 RViz 표시(config/rviz/real.rviz 그대로): TF map→odom(항등), /map(1 Hz, 그리는 중인 지도),
    /mapping/trajectory(키프레임 궤적), /race/car_pose(차). 지도 계산·저장에는 관여하지 않는다."""
    RES_L, HALF = 0.05, 30.0
    L_OCC_T = math.log(0.65 / 0.35)

    def __init__(self, node):
        from geometry_msgs.msg import PoseStamped, TransformStamped
        from nav_msgs.msg import OccupancyGrid, Path
        from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
        from tf2_ros import TransformBroadcaster
        self.M = dict(PoseStamped=PoseStamped, TransformStamped=TransformStamped, OccupancyGrid=OccupancyGrid, Path=Path)
        self.node = node
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.pub_map = node.create_publisher(OccupancyGrid, '/map', latched)
        self.pub_traj = node.create_publisher(Path, '/mapping/trajectory', 1)
        self.pub_pose = node.create_publisher(PoseStamped, '/race/car_pose', 1)
        self.tfb = TransformBroadcaster(node)
        self.L = None
        self.bbox = None
        self.n_kf = 0
        self.t_map = self.t_tf = 0.0

    def tick(self):
        node = self.node
        while self.n_kf < len(node.kf):
            try:
                self._add(node.kf[self.n_kf])
            except Exception as e:          # 표시 실패가 매핑을 멈추지 않게
                node.get_logger().warn(f'LiveViz: {e}', throttle_duration_sec=5.0)
            self.n_kf += 1
        now = time.time()
        if now - self.t_tf > 0.1:
            self.t_tf = now
            self._tf_pose()
        if now - self.t_map > 1.0:
            self.t_map = now
            self._map()

    def _add(self, k):
        x, y, th, (lx, ly), hits, miss = k
        R = self.RES_L
        if self.L is None:
            n = int(2 * self.HALF / R)
            self.L = (np.zeros((n, n), np.float32), float(x - self.HALF), float(y - self.HALF), n)
        L, x0, y0, n = self.L
        T = se2(x, y, th)
        ox, oy = T[:2, :2] @ np.array([lx, ly]) + [x, y]
        hp = hits @ T[:2, :2].T + [x, y]
        mdir = miss + th
        mp = np.stack([ox + MISS_LEN * np.cos(mdir), oy + MISS_LEN * np.sin(mdir)], 1)
        ends = np.concatenate([hp, mp])
        if not len(ends):
            return
        d = np.hypot(ends[:, 0] - ox, ends[:, 1] - oy)
        cnt = np.maximum((d / (R * 0.7)).astype(int), 1)
        idx = np.repeat(np.arange(len(ends)), cnt)
        frac = np.concatenate([np.arange(c) / c for c in cnt])
        fx = ((ox + frac * (ends[idx, 0] - ox) - x0) / R).astype(int)
        fy = ((oy + frac * (ends[idx, 1] - oy) - y0) / R).astype(int)
        ok = (fx >= 0) & (fx < n) & (fy >= 0) & (fy < n)
        if not ok.any():
            return
        L.flat[np.unique(fy[ok] * n + fx[ok])] += L_FREE
        hx = ((hp[:, 0] - x0) / R).astype(int)
        hy = ((hp[:, 1] - y0) / R).astype(int)
        okh = (hx >= 0) & (hx < n) & (hy >= 0) & (hy < n)
        L.flat[np.unique(hy[okh] * n + hx[okh])] += L_OCC - L_FREE
        np.clip(L, L_MIN, L_MAX, out=L)
        b = [int(fy[ok].min()), int(fy[ok].max()) + 1, int(fx[ok].min()), int(fx[ok].max()) + 1]
        self.bbox = b if self.bbox is None else [min(self.bbox[0], b[0]), max(self.bbox[1], b[1]),
                                                  min(self.bbox[2], b[2]), max(self.bbox[3], b[3])]

    def _map(self):
        node = self.node
        stamp = node.get_clock().now().to_msg()
        if self.L is not None and self.bbox is not None:
            L, x0, y0, n = self.L
            r0, r1, c0, c1 = self.bbox
            r0, c0 = max(r0 - 4, 0), max(c0 - 4, 0)
            r1, c1 = min(r1 + 4, n), min(c1 + 4, n)
            S = L[r0:r1, c0:c1]
            g = np.full(S.shape, -1, np.int8)
            g[S < -self.L_OCC_T] = 0
            g[S > self.L_OCC_T] = 100
            m = self.M['OccupancyGrid']()
            m.header.frame_id = 'map'
            m.header.stamp = stamp
            m.info.resolution = self.RES_L
            m.info.width, m.info.height = c1 - c0, r1 - r0
            m.info.origin.position.x = float(x0 + c0 * self.RES_L)
            m.info.origin.position.y = float(y0 + r0 * self.RES_L)
            m.info.origin.orientation.w = 1.0
            m.data = g.ravel().tolist()
            self.pub_map.publish(m)
        if node.kf:
            P = node.poses()
            p = self.M['Path']()
            p.header.frame_id = 'map'
            p.header.stamp = stamp
            for x, y, t in P:
                q = self.M['PoseStamped']()
                q.header = p.header
                q.pose.position.x, q.pose.position.y = float(x), float(y)
                q.pose.orientation.z, q.pose.orientation.w = math.sin(t / 2), math.cos(t / 2)
                p.poses.append(q)
            self.pub_traj.publish(p)

    def _tf_pose(self):
        """매핑 중에는 map = odom (항등). 조회 지연 대비로 0.2 s 앞 시각으로 발행(ROS2 mapper 노드와 같음)."""
        from rclpy.duration import Duration
        node = self.node
        now = node.get_clock().now()
        t = self.M['TransformStamped']()
        t.header.stamp = (now + Duration(seconds=0.2)).to_msg()
        t.header.frame_id, t.child_frame_id = 'map', node.fo
        t.transform.rotation.w = 1.0
        self.tfb.sendTransform(t)
        try:
            tr = node.buf.lookup_transform(node.fo, node.fb, Time())
        except Exception:
            return
        p = self.M['PoseStamped']()
        p.header.frame_id = 'map'
        p.header.stamp = tr.header.stamp
        p.pose.position.x, p.pose.position.y = tr.transform.translation.x, tr.transform.translation.y
        p.pose.orientation = tr.transform.rotation
        self.pub_pose.publish(p)


def main():
    ap = add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument('out', nargs='?', default=os.path.join(WS, 'maps', 'real', 'map'))
    ap.add_argument('--sim', action='store_true')
    ap.add_argument('--no-viz', action='store_true', help='RViz 표시(/map, TF map→odom 등) 끄기')
    a = ap.parse_args()
    base = os.path.abspath(a.out[:-5] if a.out.endswith('.yaml') else a.out)
    prof = load_profile(a.robot, a.calib)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = GraphMapper(prof, a.sim)
    viz = None if a.no_viz else LiveViz(node)
    stop = {'f': False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__('f', True))
    ui.banner(f'MAPPING · {prof["name"]}')
    ui.info(f'저장 위치 {base}.*')
    ui.info('한 바퀴 돌고 출발점을 1~2 m 지나서 세운 뒤 Ctrl+C')
    if viz:
        ui.info('RViz: Fixed Frame map, /map(1 Hz) · /mapping/trajectory · /race/car_pose · /scan  (끄기 --no-viz)')
    t_log = time.time()
    try:
        while rclpy.ok() and not stop['f']:
            rclpy.spin_once(node, timeout_sec=0.02)
            node.process()
            if viz:
                viz.tick()
            if time.time() - t_log > 5.0:
                t_log = time.time()
                print(ui.map_status(len(node.kf), node.nscan, node.ndrop, node.last), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(20):
            rclpy.spin_once(node, timeout_sec=0.02)
            node.process()
        ui.step(1, 1, '지도 저장 중 (그래프 최적화)')
        node.save(base)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
