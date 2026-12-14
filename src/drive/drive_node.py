#!/usr/bin/env python3

import os
import sys
import math
import time
import argparse
import threading
import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

REAL = '--robot' in sys.argv              # 실차 모드(로봇 프로파일): 네트워크 설정은 셸 환경 그대로
if os.environ.get('RACE_REAL') != '1' and not REAL:     # 시뮬: localhost 전용(오프라인 통신, 남의 실차에 명령 안 나가게)
    os.environ['ROS_LOCALHOST_ONLY'] = '1'  # 실차는 RACE_REAL=1 → 네트워크 사용
import rclpy  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.duration import Duration
from rclpy.time import Time
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
from geometry_msgs.msg import Twist, PoseStamped, PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Path, Odometry, OccupancyGrid
from std_msgs.msg import Empty
from sensor_msgs.msg import LaserScan
import tf2_ros

for _d in ('common', 'local_path', 'control', 'limo_car'):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', _d))
from map_grid import GridMap, curvature  # noqa: E402
import corridor_planner  # noqa: E402
import path_tracker  # noqa: E402
import escape_planner  # noqa: E402
import terminal_view as ui  # noqa: E402
PROF = None             # 실차 모드 로봇 프로파일(--robot)

# 차량
WB = 0.24               # 휠베이스
REAR = 0.12             # base_link -> 후륜축 거리
K_MAX = 1.0 / 0.56      # 최대 곡률(조향 0.42rad)
TRACK_RATIO = 0.213 / (2 * 0.24)
# 속도
V_MAX = 1.0
A_LAT = 2.2             # 횡가속 한계(m/s^2)
A_ACC = 2.0
A_DEC = 1.8
# local planner = src/local_path/corridor_planner.py (통로 + 좌우 선택 + QP). 아래는 그 설정과 막힘 탈출(Hybrid A*·후진)용 값
DS_ST = 0.4             # 막힘 탈출 목표 거리 계산 단위(예전 정거장 간격, 상태 줄 k 표시 단위)
N_ST = 18               # 상태 줄 k17 = 계획이 끝까지 열림
LITE = False            # --lite: corridor 정거장 수·횡 해상도 줄임(Jetson 계산 절약)
# 차체(바퀴 포함 0.33x0.26)를 진행방향 5개 원(반경 0.1325)으로 근사
BODY_OFF = (-0.12, -0.06, 0.0, 0.06, 0.12)
C_HARD = 0.165          # 원 중심-장애물 최소거리(반경 0.1325 + 여유 3cm)
C_TIGHT = 0.142         # 탈출 기동 충돌 검사 기준(여유 1cm)
DYN_RES = 0.025
STATIC_BIAS = 0.03      # 점유격자 셀중심 거리 -> 실제 벽면 거리 보정
LOC_HALF = 6.0          # 탈출 기동용 장애물 거리표 반경(m)
USE_BLOB_PTS = False    # 지도 박스 셀을 장애물 점으로 추가(래스터 오차로 틈이 좁아져 기본 비활성, 회피는 라이다)
M2O_TAU = 2.0           # map->odom 평활 시정수(s)
LOC_TIMEOUT = 1.0       # 실차: map->odom 이 이만큼 안 오면 정지(s)
STOP_MARGIN = 0.35      # 막혔을 때 정지 여유(m)
REV_T = 0.9             # 복구 후진 시간(s)
MAN_TIME = 3.0          # Hybrid A* 탐색 시간 한도(s)
DEBUG = bool(__import__('os').environ.get('RACE_DEBUG'))
LATENCY = 0.14          # 명령 → 차 반응 지연(s, 11-18 실측). 보정 파일 calib.latency 가 있으면 그 값
TF_SLACK = 0.2          # corridor: 스캔 시각 TF가 없으면 이 시간(s) 안의 최신 TF 사용(버리지 않음 → 인식 지연 감소)


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def speed_profile(kap, ds, vlim, v0, v_end=None):
    v = np.minimum(vlim, np.sqrt(A_LAT / np.maximum(np.abs(kap), 1e-3)))
    # 좌회전 시 adapter가 우후륜 속도로 클램프 -> 중심속도 상한
    left = kap > 0
    v[left] = np.minimum(v[left], V_MAX / (1 + TRACK_RATIO * WB * kap[left]))
    if v_end is not None:
        v[-1] = min(v[-1], v_end)
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * A_DEC * ds))
    v[0] = min(v[0], max(v0, 0.0) + 0.5)
    for i in range(1, len(v)):
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * A_ACC * ds))
    return v


class Race(Node):
    def __init__(self, a):
        super().__init__('race_driver', parameter_overrides=[
            rclpy.parameter.Parameter('use_sim_time', value=a.sim_time)])
        self.a = a
        # 지도의 독립 장애물(박스)은 벽이 아니라 '장애물 점'으로 취급: 정밀거리/장애물 여유 적용
        self.m = GridMap(a.map, np.loadtxt(a.traj, delimiter=',', skiprows=1)[:, :2] if a.traj else None,
                         drop_blobs=True, unknown_free=True)
        bm = self.m.blobs & ~ndimage.binary_erosion(self.m.blobs)
        rr, cc = np.nonzero(bm)
        self.blob_pts = self.m.xy(rr, cc) if len(rr) else np.zeros((0, 2))
        if len(self.blob_pts):
            ui.event('MAP', f'지도 장애물 셀 {len(self.blob_pts)}개 → 장애물로 처리')
        R = np.loadtxt(a.line, delimiter=',', skiprows=1)
        Q = np.vstack([R, R[:1]])
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(Q, axis=0).T))])
        self.L = s[-1]
        self.cs = CubicSpline(s, Q, bc_type='periodic')
        self.ds = 0.05
        self.s = np.arange(0, self.L, self.ds)
        self.R = self.cs(self.s)
        d1 = self.cs(self.s, 1)
        self.T = d1 / np.hypot(d1[:, 0], d1[:, 1])[:, None]
        self.N = np.stack([-self.T[:, 1], self.T[:, 0]], 1)
        self.kap = curvature(self.R)
        self.n = len(self.s)
        ui.event('PATH', f'레이스라인 {self.L:.2f} m · 최대곡률 {np.abs(self.kap).max():.2f}')

        if a.odom:
            # odom 모드: map = odom 항등 static TF (RViz 의 map 고정 프레임에서 경로/차량 화살표 표시용)
            self.stf = tf2_ros.StaticTransformBroadcaster(self)
            st = TransformStamped()
            st.header.frame_id = 'map'
            st.child_frame_id = 'odom'
            st.transform.rotation.w = 1.0
            self.stf.sendTransform(st)
        cg_ctrl = MutuallyExclusiveCallbackGroup()
        cg_sens = MutuallyExclusiveCallbackGroup()
        cg_plan = MutuallyExclusiveCallbackGroup()
        if PROF is not None:            # 실차: 로봇에 맞는 명령(LIMO1 Twist /cmd_vel, Pro AckermannDrive /limo/ack_cmd)
            from vehicle_spec import CmdSender
            self.pub = CmdAdapter(CmdSender(self, PROF))
        else:
            self.pub = self.create_publisher(Twist, '/cmd_vel', 1)
        self.pub_path = self.create_publisher(Path, '/race/local_path', 1)
        qtl = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.pub_line = self.create_publisher(Path, '/race/raceline', qtl)
        self.pub_init = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 1)
        T = PROF['topics'] if PROF is not None else {'scan': '/scan', 'odom': '/odom'}
        self.create_subscription(LaserScan, T['scan'], self.on_scan, qos_profile_sensor_data, callback_group=cg_sens)
        self.create_subscription(Odometry, T['odom'], self.on_odom, 10, callback_group=cg_ctrl)
        # 출발 신호(/race/go): python3 src/drive/go.py 또는 ros2 topic pub --once /race/go std_msgs/msg/Empty
        self.create_subscription(Empty, '/race/go', self.on_go, 10, callback_group=cg_ctrl)
        self.pub_line.publish(self.to_path(self.R[::4]))
        # 불러온 지도를 /map 으로 발행(저장된 지도로 시작할 때 RViz 에 지도 표시. 매퍼가 없을 때만 의미)
        self.pub_map = self.create_publisher(OccupancyGrid, '/map', qtl)
        self.pub_map.publish(self.map_msg(a.map))

        self.v_meas = 0.0
        self.m2o = None
        self.t_m2o = 0.0
        self.man = None            # Hybrid A* 탈출 기동 상태
        self.blocked_t = None
        self.obs = []              # (t, Nx2 points in map)
        self.virt = []             # (만료 t, Nx2) 막혀서 못 움직인 쪽 가상 장애물(붙은 물체는 라이다 최소거리 안이라 안 보임)
        self.idx = None            # 레이스라인 진행 인덱스
        self.plan = None           # dict(P, v, s_abs, o)
        self.obs_P = np.zeros((0, 2))
        self.go = a.go
        self.t_go = None
        self.lap_t0 = None
        self.laps = 0
        self.last_idx_for_lap = None
        self.stuck_t = None
        self.recover_until = 0.0
        self.recover_steer = 0.0
        self.stat = {}
        self.t_log = 0.0
        self.use_corridor()
        # 플래너(느릴 수 있음)와 제어(40Hz)를 다른 스레드에서 -> 계획 중에도 조향 갱신 유지
        self.create_timer(0.1, self.plan_step, callback_group=cg_plan)
        self.create_timer(0.025, self.control_step, callback_group=cg_ctrl)
        # TF 전용 스레드는 노드의 다른 콜백(/scan 등)도 돌리므로, 상태 변수를 모두 만든 뒤 마지막에 시작
        # (먼저 시작하면 초기화 도중 도착한 스캔이 on_scan 에서 AttributeError -> TF 스레드 종료)
        self.tfb = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.tfb, self, spin_thread=True)   # TF 는 전용 스레드

    # ---------- 유틸 ----------
    @staticmethod
    def map_msg(yml):
        import yaml
        from PIL import Image
        y = yaml.safe_load(open(yml))
        p = y['image'] if os.path.isabs(y['image']) else os.path.join(os.path.dirname(os.path.abspath(yml)), y['image'])
        img = np.array(Image.open(p).convert('L'))[::-1]          # 아래쪽 행이 원점
        g = np.full(img.shape, -1, np.int8)
        g[img >= 250] = 0
        g[img <= 50] = 100
        m = OccupancyGrid()
        m.header.frame_id = 'map'
        m.info.resolution = float(y['resolution'])
        m.info.height, m.info.width = img.shape
        m.info.origin.position.x, m.info.origin.position.y = float(y['origin'][0]), float(y['origin'][1])
        m.info.origin.orientation.w = 1.0
        m.data = g.ravel().tolist()
        return m

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def to_path(self, P):
        msg = Path()
        msg.header.frame_id = 'map'
        for x, y in P:
            ps = PoseStamped()
            ps.header.frame_id = 'map'
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        return msg

    # map->odom(AMCL 보정)을 저역통과 필터로 평활: AMCL 순간 떨림 제거, 느린 드리프트는 추종
    def update_m2o(self):
        if self.a.odom:                 # odom 지도 모드: map = odom (AMCL 없음)
            self.m2o = np.zeros(3)
            return
        try:
            t = self.tfb.lookup_transform('map', 'odom', Time())
        except Exception:
            return
        self.m2o_stamp = Time.from_msg(t.header.stamp).nanoseconds * 1e-9
        tr = t.transform
        z = np.array([tr.translation.x, tr.translation.y, yaw_of(tr.rotation)])
        tn = self.now()
        if self.m2o is None or np.hypot(*(z[:2] - self.m2o[:2])) > 0.5:
            self.m2o = z
        else:
            tau = M2O_TAU if self.go else 0.3
            a = 1.0 - math.exp(-max(tn - self.t_m2o, 0.0) / tau)
            dth = math.atan2(math.sin(z[2] - self.m2o[2]), math.cos(z[2] - self.m2o[2]))
            self.m2o = self.m2o + a * np.array([z[0] - self.m2o[0], z[1] - self.m2o[1], dth])
        self.t_m2o = tn

    def to_map(self, x, y, th):
        mx, my, mth = self.m2o
        c, s_ = math.cos(mth), math.sin(mth)
        return mx + c * x - s_ * y, my + s_ * x + c * y, th + mth

    def pose(self):
        if self.m2o is None:
            return None
        try:
            t = self.tfb.lookup_transform('odom', 'base_link', Time())
        except Exception:
            return None
        tr = t.transform
        return self.to_map(tr.translation.x, tr.translation.y, yaw_of(tr.rotation))

    def send_initialpose(self, x, y, yaw):
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        msg.pose.pose.orientation.z = math.sin(yaw / 2)
        msg.pose.pose.orientation.w = math.cos(yaw / 2)
        c = [0.0] * 36
        c[0] = c[7] = 0.02 ** 2
        c[35] = 0.03 ** 2
        msg.pose.covariance = c
        self.pub_init.publish(msg)

    # ---------- 센서 ----------
    def on_go(self, _):
        if not self.go:
            self.go = True

    def on_odom(self, m):
        if PROF is not None:            # Pro 드라이버 odom 버그 역산 + 바퀴 배율 보정
            from sensor_hub import odom_speed
            self.v_meas = odom_speed(m) * float(PROF['calib'].get('odom_scale', 1.0))
        else:
            self.v_meas = m.twist.twist.linear.x

    # ---------- corridor planner (src/local_path/corridor_planner.py) ----------
    def use_corridor(self):
        self.cp = corridor_planner.CorridorPlanner(self.R, self.m.clear)
        p = self.cp.p
        p.VMAX, p.A_LAT, p.A_ACC, p.A_DEC, p.STOP_MARGIN = V_MAX, A_LAT, A_ACC, A_DEC, STOP_MARGIN
        p.BODY_OFF, p.C_HARD, p.STATIC_BIAS, p.KAP_MAX = BODY_OFF, C_HARD, STATIC_BIAS, 0.95 * K_MAX
        if LITE:
            p.K, p.DLAT = 20, 0.04                                 # 5 m, 횡 4 cm
        self.og = corridor_planner.ObstacleGrid(self.m.clear, self.cp.near_line)
        ui.event('PATH', f'local planner: corridor (통로 {p.K}×{p.DS} m, 곡률 상한 {p.KAP_MAX:.2f})')

    def scan_pose(self, sc):
        """스캔 시각의 라이다 자세(map). 정확한 시각 TF가 없으면 TF_SLACK 안의 최신 TF."""
        st = Time.from_msg(sc.header.stamp)
        try:
            t = self.tfb.lookup_transform('odom', sc.header.frame_id, st, timeout=Duration(seconds=0.02))
        except Exception:
            try:
                t = self.tfb.lookup_transform('odom', sc.header.frame_id, Time())
            except Exception:
                return None
            if abs((Time.from_msg(t.header.stamp) - st).nanoseconds) > TF_SLACK * 1e9:
                return None
        tr = t.transform
        return self.to_map(tr.translation.x, tr.translation.y, yaw_of(tr.rotation))

    def on_scan_corridor(self, sc):
        pose = self.scan_pose(sc)
        if pose is None:
            return
        if PROF is not None:
            from vehicle_spec import scan_valid
            ang, r = scan_valid(sc, PROF)
        else:
            r = np.asarray(sc.ranges, dtype=float)
            ang = sc.angle_min + np.arange(len(r)) * sc.angle_increment
            ok = np.isfinite(r) & (r > max(sc.range_min, 0.12))
            r, ang = r[ok], ang[ok]
        tnow = self.now()
        self.og.update(tnow, pose, ang, r, abs(sc.angle_increment))
        self.obs = [(tnow, self.og.points())]          # 막힘 탈출(Hybrid A*)·가상 장애물 계산은 예전 코드 그대로 사용

    def plan_step_corridor(self, t0):
        p = self.pose()
        if p is None or self.man is not None:
            return
        x, y, yaw = p
        i0, o0 = self.project(x, y)
        self.idx = i0
        if self.a.global_only:
            self.plan_global(i0, o0, t0)
            return
        pts = self.og.points()
        tv = self.now()
        self.virt = [v for v in self.virt if v[0] > tv]
        if self.virt:
            pts = np.vstack([pts] + [v[1] for v in self.virt])
        self.cp.set_obstacles(pts)
        out = self.cp.plan(x, y, yaw, self.v_meas, vmax=V_MAX)
        st = self.cp.stat
        kk = int(st.get('kk', -1))
        blocked = bool(st.get('blocked', True))
        kk_l = int(kk * self.cp.p.DS / DS_ST)                    # 예전 정거장 단위(탈출 목표 거리 계산용)
        if blocked and kk_l <= 3 and self.go and abs(self.v_meas) < 0.05:
            if self.blocked_t is None:
                self.blocked_t = tv
            elif tv - self.blocked_t > 0.6:
                self.blocked_t = None
                self.build_dyn(x, y)
                if self.try_maneuver(x, y, yaw, i0, max(kk_l, 0)):
                    return
        else:
            self.blocked_t = None
        pt = (time.perf_counter() - t0) * 1000
        if out is None:
            self.plan = None
            self.stat.update(blocked=True, kk=-1, nobs=len(pts), pt=pt)
            return
        P = out['P']
        self.plan = dict(P=P, v=out['v'], tight=np.ones(len(P)), t=tv)
        self.pub_path.publish(self.to_path(P))
        self.stat.update(blocked=blocked, kk=kk_l if blocked else N_ST - 1, nobs=len(pts), o0=o0,
                         cmin=float(st.get('cmin', 0.0)), tight=False, pt=pt)

    def on_scan(self, sc):
        if self.m2o is not None:
            self.on_scan_corridor(sc)

    # ---------- 레이스라인 투영 ----------
    def project(self, x, y):
        if self.idx is None:
            cand = np.arange(self.n)
        else:
            cand = (self.idx + np.arange(-40, 120)) % self.n
        d = np.hypot(self.R[cand, 0] - x, self.R[cand, 1] - y)
        i = int(cand[np.argmin(d)])
        dx, dy = x - self.R[i, 0], y - self.R[i, 1]
        o = dx * self.N[i, 0] + dy * self.N[i, 1]
        return i, o

    # ---------- 로컬 장애물 clearance ----------
    def build_dyn(self, x, y):
        pts = [p for _, p in self.obs if len(p)]
        tv = self.now()
        self.virt = [v for v in self.virt if v[0] > tv]
        pts += [v[1] for v in self.virt]
        if USE_BLOB_PTS and len(self.blob_pts):
            bp = self.blob_pts
            near = (np.abs(bp[:, 0] - x) < LOC_HALF) & (np.abs(bp[:, 1] - y) < LOC_HALF)
            if near.any():
                pts.append(bp[near])
        res = DYN_RES
        n = int(2 * LOC_HALF / res)
        self.dyn_origin = (x - LOC_HALF, y - LOC_HALF)
        if not pts:
            self.dyn = None
            self.obs_P = np.zeros((0, 2))
            return 0
        P = np.vstack(pts)
        ix = ((P[:, 0] - self.dyn_origin[0]) / res).astype(int)
        iy = ((P[:, 1] - self.dyn_origin[1]) / res).astype(int)
        k = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        if not k.any():
            self.dyn = None
            self.obs_P = np.zeros((0, 2))
            return 0
        g = np.ones((n, n), bool)
        g[iy[k], ix[k]] = False
        self.dyn = ndimage.distance_transform_edt(g) * res
        # 가까운 거리는 실제 점까지 정확히(KD-tree), 1cm 격자로 중복 제거
        Pk = np.unique(np.round(P[k] / 0.01).astype(np.int64), axis=0) * 0.01
        self.kdt = cKDTree(Pk)
        self.obs_P = Pk
        return int(k.sum())

    def clear2(self, P):
        """(정적맵 clearance, 장애물 clearance)"""
        cm = self.m.clear(P)
        c = cm - STATIC_BIAS
        if self.dyn is None:
            return c, np.full(len(P), LOC_HALF)
        res = DYN_RES
        ox, oy = self.dyn_origin
        d = ndimage.map_coordinates(self.dyn, [(P[:, 1] - oy) / res, (P[:, 0] - ox) / res],
                                    order=1, mode='constant', cval=LOC_HALF)
        near = d < 0.3
        if near.any():
            d[near] = self.kdt.query(P[near], k=1, workers=-1)[0]
        return c, d

    def clear(self, P):
        c, d = self.clear2(P)
        return np.minimum(c, d)

    def body_clear(self, P, H):
        """P(...,2) 위치, H(...) 진행방향 -> 차체 3원 중 최소 clearance"""
        sh = P.shape[:-1]
        P = P.reshape(-1, 2)
        H = np.broadcast_to(H, sh).reshape(-1)
        cs = cd = None
        for d in BODY_OFF:
            Q = P + d * np.stack([np.cos(H), np.sin(H)], 1)
            a, b = self.clear2(Q)
            cs = a if cs is None else np.minimum(cs, a)
            cd = b if cd is None else np.minimum(cd, b)
        return cs.reshape(sh), cd.reshape(sh)

    # ---------- 플래너 ----------
    def plan_step(self):
        self.plan_step_corridor(time.perf_counter())

    def plan_global(self, i0, o0, t0):
        # --global-only: local planner 없이 레이스라인(global path) 앞 구간을 그대로 추종
        idx = (i0 + np.arange(int(N_ST * DS_ST / self.ds) + 1)) % self.n
        P = self.R[idx]
        v = speed_profile(self.kap[idx], self.ds, np.full(len(P), V_MAX), abs(self.v_meas))
        self.plan = dict(P=P, v=v, tight=np.ones(len(P)), t=self.now())
        self.stat.update(blocked=False, kk=N_ST - 1, nobs=0, o0=o0, cmin=0.0, tight=False,
                         pt=(time.perf_counter() - t0) * 1000)

    # ---------- 회피 방향 유지 ----------
    # ---------- 제어 ----------
    def tracker(self):
        """경로 추종기(src/control/path_tracker.py). 프로파일 설정(WB·K_MAX 등) 뒤에 만들도록 처음 쓸 때 생성."""
        if getattr(self, 'trk', None) is None:
            lat = LATENCY
            if PROF is not None:
                lat = float(PROF.get('calib', {}).get('latency', lat))
            self.trk = path_tracker.Tracker(WB, K_MAX, A_LAT, REAR, delay=lat, dt=0.025)
        if not isinstance(self.pub, CmdRecorder):
            self.pub = CmdRecorder(self.pub)          # 탈출·후진·정지 명령도 추종기 명령 기록에 남긴다
        return self.trk

    def control_step(self):
        trk = self.tracker()
        tnow = self.now()
        self.pub.last = None
        if not self._control(tnow, trk) and self.pub.last is not None:
            v, w = self.pub.last                      # 추종기를 안 거친 명령(정지·후진·탈출 기동)
            trk.note(tnow, v, w / v if abs(v) > 1e-3 else trk.k_prev)   # 정지 명령은 조향 유지(CmdAdapter)

    def _control(self, tnow, trk):
        """한 번의 제어. 경로 추종기로 명령을 냈으면 True."""
        self.update_m2o()
        p = self.pose()
        cmd = Twist()
        if PROF is not None and self.go and tnow - getattr(self, 'm2o_stamp', tnow) > LOC_TIMEOUT:
            if not getattr(self, 'loc_warned', False):          # 위치추정 끊김 → 정지(재개되면 다시 달림)
                ui.event('LOC', f'위치추정(map→odom) {tnow - self.m2o_stamp:.1f} s 끊김 → 정지', 'error')
                self.loc_warned = True
            self.pub.publish(cmd)
            return False
        self.loc_warned = False
        if p is None or not self.go:
            self.pub.publish(cmd)
            return False
        if self.t_go is None:
            self.t_go = tnow
            self.lap_t0 = tnow
            ui.out(ui.c('▶▶ GO — 출발', 'green', 'bold'))
        x, y, yaw = p
        self.lap_check(tnow)
        if tnow < self.recover_until:
            # 후진하며 차 앞머리를 가려던 방향으로 돌림 (yaw rate 부호 = 목표 회전 방향)
            cmd.linear.x = -0.3
            cmd.angular.z = 0.3 * 0.8 * K_MAX * self.recover_steer
            self.pub.publish(cmd)
            return False
        if self.man is not None:
            self.follow_maneuver(tnow, x, y, yaw)
            return False
        pl = self.plan
        if pl is None or len(pl['P']) < 3:
            self.pub.publish(cmd)
            return False
        # 경로 추종: 지연 보상 + 곡률 피드포워드 + LQR (src/control/path_tracker.py)
        vcmd, kap = trk.step(tnow, x, y, yaw, self.v_meas, pl['P'], pl['v'])
        cmd.linear.x = vcmd
        cmd.angular.z = vcmd * kap
        self.pub.publish(cmd)
        self.check_stuck(tnow, vcmd, kap)
        if tnow - self.t_log > 0.5:
            self.t_log = tnow
            st = self.stat
            print(ui.drive_status(tnow - self.t_go, self.laps + 1,
                                  self.s[self.idx] if self.idx is not None else 0.0,
                                  self.v_meas, vcmd, st.get('o0', 0), st.get('cmin', 0), st.get('nobs', 0),
                                  st.get('blocked'), st.get('tight'), st.get('kk'), st.get('pt', 0)), flush=True)
        return True

    def check_stuck(self, tnow, vcmd, kap=0.0):
        if vcmd > 0.15 and abs(self.v_meas) < 0.04:
            if self.stuck_t is None:
                self.stuck_t = tnow
            elif tnow - self.stuck_t > 1.2:
                self.stuck_t = None
                self.mark_contact(1.0)
                p = self.pose()
                if (p is not None and self.idx is not None and not self.a.global_only
                        and self.try_maneuver(*p, self.idx, 0)):
                    return
                pref = math.copysign(1.0, kap) if abs(kap) > 0.1 else 0.0
                self.start_reverse(tnow, pref)
        else:
            self.stuck_t = None

    # ---------- Hybrid A* 탈출 ----------
    def try_maneuver(self, x, y, yaw, i0, kk):
        self.pub.publish(Twist())
        t0 = time.time()
        step = int(round(DS_ST / self.ds))
        d0 = max(1.6, (kk + 2) * DS_ST + 0.6)
        goal = None
        for dist in np.arange(d0, 6.0, 0.25):
            j = (i0 + int(dist / self.ds)) % self.n
            th = math.atan2(self.T[j, 1], self.T[j, 0])
            if np.minimum(*self.body_clear(self.R[j][None], np.array([th]))).min() >= 0.25:
                goal = (self.R[j, 0], self.R[j, 1], th)
                break
        if goal is None:
            ui.event('ESCAPE', '탈출 목표점 없음', 'warn')
            return False
        # 로컬 clearance 격자 미리 계산 -> 탐색 중 충돌검사는 배열 인덱싱만
        res = 0.025
        half = 0.5 * math.hypot(goal[0] - x, goal[1] - y) + 1.5
        cx, cy = (x + goal[0]) / 2, (y + goal[1]) / 2
        n = int(2 * half / res)
        gx = cx - half + (np.arange(n) + 0.5) * res
        gy = cy - half + (np.arange(n) + 0.5) * res
        XX, YY = np.meshgrid(gx, gy)
        G = self.clear(np.stack([XX.ravel(), YY.ravel()], 1)).reshape(n, n)
        ox, oy = cx - half, cy - half

        def lookup(Q):
            ix = ((Q[:, 0] - ox) / res).astype(int)
            iy = ((Q[:, 1] - oy) / res).astype(int)
            inside = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
            out = np.zeros(len(Q))
            out[inside] = G[iy[inside], ix[inside]]
            return out

        def body_c(P, H):
            c = np.full(len(P), 9.0)
            u = np.stack([np.cos(H), np.sin(H)], 1)
            for off in BODY_OFF:
                c = np.minimum(c, lookup(P + off * u))
            return c

        thr = C_TIGHT + 0.005
        c_start = float(body_c(np.array([[x, y]]), np.array([yaw]))[0])

        def ok_body(P, H):
            # 시작점 0.35m 이내는 현재 clearance 까지 허용(이미 붙어 있어도 빠져나오는 동작 탐색)
            near = np.hypot(P[:, 0] - x, P[:, 1] - y) < 0.35
            t = np.where(near, min(thr, c_start - 0.01), thr)
            return body_c(P, H) >= t

        path = escape_planner.plan((x, y, yaw), goal, ok_body, lambda P: lookup(P) >= 0.13, max_time=MAN_TIME)
        dt = time.time() - t0
        if path is None or len(path) < 2:
            ui.event('ESCAPE', f'Hybrid A* 실패 ({dt:.2f} s)', 'warn')
            return False
        A = np.array(path)
        A[0, 3] = A[1, 3]
        nrev = int((A[:, 3] < 0).sum())
        ui.event('ESCAPE', f'Hybrid A* 탈출 경로 {len(A)}점 · 후진 {nrev}점 · {dt:.2f} s', 'warn')
        segs = []
        cur = [A[0]]
        for a in A[1:]:
            if a[3] != cur[-1][3] and len(cur) > 1:
                segs.append(np.array(cur))
                cur = [cur[-1].copy()]
                cur[0][3] = a[3]
            cur.append(a)
        segs.append(np.array(cur))
        self.man = dict(segs=segs, k=0, t0=self.now())
        self.pub_path.publish(self.to_path(A[:, :2]))
        return True

    def follow_maneuver(self, tnow, x, y, yaw):
        cmd = Twist()
        mn = self.man
        if abs(self.v_meas) > 0.05:
            mn['t_move'] = tnow
        if tnow - mn['t0'] > 20.0 or tnow - mn.get('t_move', mn['t0']) > 1.5:
            ui.event('ESCAPE', '탈출 기동 정지/시간초과 → 해제', 'warn')
            S = mn['segs'][mn['k']]
            self.mark_contact(S[-1, 3] if S[-1, 3] != 0 else 1.0)
            self.man = None
            self.pub.publish(cmd)
            # 장애물에 닿아 있으면 라이다 최소거리(0.12m) 안이라 안 보이고 기억도 사라져 같은 전진 경로를 반복 -> 일단 후진
            self.start_reverse(tnow, 0.0)
            return
        S = mn['segs'][mn['k']]
        d = S[-1, 3] if S[-1, 3] != 0 else 1.0
        # 후륜축 기준 경로
        Rr = S[:, :2] - REAR * np.stack([np.cos(S[:, 2]), np.sin(S[:, 2])], 1)
        rx, ry = x - REAR * math.cos(yaw), y - REAR * math.sin(yaw)
        dist = np.hypot(Rr[:, 0] - rx, Rr[:, 1] - ry)
        ic = int(np.argmin(dist))
        end = Rr[-1]
        hd = np.array([math.cos(yaw), math.sin(yaw)]) * d
        if math.hypot(*(end - [rx, ry])) < 0.08 or (ic == len(Rr) - 1 and np.dot(end - [rx, ry], hd) < 0.02):
            mn['k'] += 1
            if mn['k'] >= len(mn['segs']):
                ui.event('ESCAPE', '✔ 탈출 기동 완료')
                self.man = None
                self.cp.prev = None                      # 탈출 뒤에는 좌우 선택을 새로
                self.obs_keep_t = tnow
            self.pub.publish(cmd)
            return
        ld = 0.3
        far = np.where((dist >= ld) & (np.arange(len(Rr)) > ic))[0]
        tx, ty = Rr[far[0]] if len(far) else end
        hdg = yaw if d > 0 else yaw + math.pi
        al = math.atan2(ty - ry, tx - rx) - hdg
        Ld = max(math.hypot(tx - rx, ty - ry), 0.1)
        kap = max(-K_MAX, min(K_MAX, 2 * math.sin(al) / Ld))
        u = 0.25
        cmd.linear.x = u * d
        cmd.angular.z = u * kap
        self.pub.publish(cmd)
        if tnow - self.t_log > 0.5:
            self.t_log = tnow
            ui.out(f'   {ui.c("↻ 기동", "yellow")} 구간 {mn["k"] + 1}/{len(mn["segs"])} {ui.c("│", "gray")} '
                   f'{"전진" if d > 0 else "후진"} {ui.c("│", "gray")} 진행 {ic}/{len(Rr)} {ui.c("│", "gray")} '
                   f'남은 {math.hypot(*(end - [rx, ry])):.2f} m {ui.c("│", "gray")} pos ({x:.2f}, {y:.2f}, {yaw:+.2f}) '
                   f'{ui.c("│", "gray")} κ {kap:+.2f} {ui.c("│", "gray")} v {self.v_meas:+.2f}')

    def mark_contact(self, d):
        """막혀서 못 움직인 쪽(d=+1 앞코, -1 꽁무니) 바로 앞에 가상 장애물 점 8s"""
        p = self.pose()
        if p is None:
            return
        x, y, yaw = p
        u = np.array([math.cos(yaw), math.sin(yaw)])
        nrm = np.array([-u[1], u[0]])
        c = np.array([x, y]) + d * 0.27 * u
        P = c + np.linspace(-0.15, 0.15, 11)[:, None] * nrm
        self.virt.append((self.now() + 8.0, P))
        ui.event('ESCAPE', f'{"앞" if d > 0 else "뒤"} 막힘 → 가상 장애물 표시', 'warn')

    def start_reverse(self, tnow, pref):
        # 연달아 막히면(6s 안) 후진을 점점 길게: 0.9 -> 1.6 -> 2.3s
        self.n_rev = getattr(self, 'n_rev', 0) + 1 if tnow - getattr(self, 't_rev', -99.0) < 6.0 else 1
        self.t_rev = tnow
        rt = REV_T + 0.7 * min(self.n_rev - 1, 2)
        st = self.pick_reverse(pref)
        if st is None:
            # 손 떼고 달려야 하므로 대기하지 않음: 검사 실패해도 가려던 쪽으로 조향하며 후진(앞코 돌리기)
            st = pref
            ui.event('ESCAPE', f'정지 감지 → 후진 검사 실패, 그래도 후진 (조향 {st:+.0f}, {rt:.1f} s)', 'warn')
        else:
            ui.event('ESCAPE', f'정지 감지 → 후진 (조향 {st:+.0f}, {rt:.1f} s)', 'warn')
        self.recover_until = tnow + rt
        self.recover_steer = st
        self.stuck_t = None

    def pick_reverse(self, pref):
        """후진 궤적(0.3m/s x REV_T) 충돌검사: 선호 조향 -> 직진 -> 반대 순"""
        p = self.pose()
        if p is None:
            return None
        x0, y0, th0 = p
        cs0, cd0 = self.body_clear(np.array([[x0, y0]]), np.array([th0]))
        thr = min(C_HARD - 0.03, float(min(cs0.min(), cd0.min())) - 0.005)
        for st in dict.fromkeys([pref, 0.0, -pref, 1.0, -1.0]):
            w = 0.3 * 0.8 * K_MAX * st
            x, y, th = x0, y0, th0
            P, H = [], []
            for _ in range(int(REV_T / 0.05)):
                th += w * 0.05
                x -= 0.3 * 0.05 * math.cos(th)
                y -= 0.3 * 0.05 * math.sin(th)
                P.append((x, y))
                H.append(th)
            cs, cd = self.body_clear(np.array(P), np.array(H))
            if np.minimum(cs, cd).min() >= thr:
                return st
        return None

    def lap_check(self, tnow):
        if self.idx is None:
            return
        if self.last_idx_for_lap is not None:
            # 출발 직후(출발점이 레이스라인 시작점 살짝 뒤) 통과는 랩으로 세지 않음: 랩1 시간은 엔터 시점부터
            if self.last_idx_for_lap > self.n * 0.9 and self.idx < self.n * 0.1 and tnow - self.lap_t0 > 5.0:
                self.laps += 1
                lt = tnow - self.lap_t0
                self.lap_t0 = tnow
                prev = getattr(self, 'lap_prev', None)
                best = min(getattr(self, 'lap_best', lt), lt)
                self.lap_prev, self.lap_best = lt, best
                print(ui.lap_line(self.laps, lt, best, prev), flush=True)
        self.last_idx_for_lap = self.idx


def curvature_open(P):
    if len(P) < 3:
        return np.zeros(len(P))
    k = np.zeros(len(P))
    a, b, c = P[:-2], P[1:-1], P[2:]
    d1 = (c - a) / 2
    d2 = c - 2 * b + a
    num = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    k[1:-1] = num / np.maximum(np.hypot(d1[:, 0], d1[:, 1]) ** 3, 1e-9)
    k[0], k[-1] = k[1], k[-2]
    return ndimage.uniform_filter1d(k, 5)


class CmdRecorder:
    """발행기 감싸기: 마지막으로 보낸 (v, ω)를 기억(경로 추종기의 명령 기록용). 나머지는 그대로 넘긴다."""

    def __init__(self, inner):
        self.inner, self.last = inner, None

    def publish(self, tw):
        self.last = (float(tw.linear.x), float(tw.angular.z))
        self.inner.publish(tw)

    def __getattr__(self, k):
        return getattr(self.inner, k)


class CmdAdapter:
    """Twist(속도, 회전속도 ω = v·κ)를 받아 로봇 명령(CmdSender: 속도 + 조향각 δ = atan(L·κ))으로 발행."""

    def __init__(self, sender):
        self.s = sender
        self.steer = 0.0

    def publish(self, tw):
        v, w = tw.linear.x, tw.angular.z
        if abs(v) > 1e-3:
            self.steer = math.atan(WB * w / v)
        # 속도 0(정지·막힘)이면 조향은 직전 값 유지: 피하던 중 바퀴를 펴면 서는 동안 직진해 장애물로 들어간다
        self.s.send(v, self.steer)


def stop_car(node, n=10):
    """정지 명령(속도 0) 반복 발행: Gazebo 플러그인은 마지막 명령을 유지하므로 종료 전에 반드시 필요"""
    node.go = False
    for _ in range(n):
        try:
            node.pub.publish(Twist())
        except Exception:
            return
        time.sleep(0.03)


def main():
    ws = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    base = os.path.join(ws, 'maps', 'exam', 'map')
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default=base + '.yaml')
    ap.add_argument('--line', default=None, help='기본: MAP_raceline.csv')
    ap.add_argument('--init', nargs=3, type=float)
    ap.add_argument('--traj', default=None, help='매핑 주행 궤적(지도 미관측 보정). 기본: MAP_traj.csv')
    ap.add_argument('--go', action='store_true', help='대기 없이 바로 출발(테스트용)')
    ap.add_argument('--enter', action='store_true', help='엔터로 출발(exam.py 통합 실행용)')
    ap.add_argument('--odom', action='store_true', help='(호환용) --init 없으면 항상 odom 모드')
    ap.add_argument('--robot', default=None, help='실차 모드: limo1 | limo_pro (프로파일). 위치는 localizer_node.py의 TF map→odom')
    ap.add_argument('--calib', default=None, help='로봇별 보정 yaml')
    ap.add_argument('--sim', action='store_true', help='--robot 과 함께: 시뮬 시간 사용(실차 흉내 시뮬)')
    ap.add_argument('--vmax', type=float, default=None, help='최고 속도 m/s (첫 실차 시험은 0.3~0.5)')
    ap.add_argument('--lite', action='store_true', help='계산 줄이기(Jetson): 통로 5 m, 횡 해상도 4 cm')
    ap.add_argument('--global-only', action='store_true',
                    help='local planner 끔: 레이스라인만 추종(장애물 회피 없음, Q1 장애물 없는 맵 전용)')
    a = ap.parse_args()
    stem = os.path.splitext(a.map)[0]
    if a.line is None:
        a.line = stem + '_raceline.csv'
    if a.traj is None and os.path.exists(stem + '_traj.csv'):
        a.traj = stem + '_traj.csv'
    a.odom = a.init is None
    a.sim_time = True
    global PROF, WB, REAR, K_MAX, TRACK_RATIO, V_MAX, M2O_TAU, LITE
    if a.lite:
        LITE = True
        ui.event('SYS', 'lite 모드 · 통로 5 m · 횡 해상도 4 cm')
    if a.vmax is not None:
        V_MAX = a.vmax
    if a.robot:
        from vehicle_spec import load_profile
        PROF = load_profile(a.robot, a.calib)
        veh = PROF['vehicle']
        WB = float(veh['wheelbase'])
        REAR = WB / 2                                   # LIMO base_link = 앞뒤 바퀴 가운데
        K_MAX = math.tan(0.9 * float(veh.get('max_steer_center', 0.41))) / WB
        TRACK_RATIO = float(veh.get('track', 0.172)) / (2 * WB)
        a.odom = False                                  # map→odom 은 localizer_node.py 가 발행
        a.init = None                                   # localizer 가 _traj.csv 출발 pose 로 초기화(/initialpose 안 보냄)
        a.sim_time = a.sim
        M2O_TAU = 0.5                                   # 자체 PF는 AMCL보다 매끄러움 → 보정을 빨리 따라감
        ui.banner(f'AUTONOMOUS DRIVE · {PROF["name"]}')
        ui.table([('명령 토픽', PROF['topics']['cmd']), ('휠베이스', f'{WB} m'), ('최대 곡률', f'{K_MAX:.2f} /m'),
                  ('속도 상한', f'{V_MAX} m/s'), ('sim_time', str(a.sim_time))])
        ui.rule()
    # Ctrl+C 를 rclpy 가 가로채 통신을 먼저 끊지 않게: KeyboardInterrupt 로 받아 정지 명령을 보낸 뒤 종료
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Race(a)
    try:
        run(node, a)
    except KeyboardInterrupt:
        pass
    finally:
        stop_car(node)
        ui.out()
        ui.ok('정지 명령 발행 → 종료')
        if rclpy.ok():
            rclpy.shutdown()


def run(node, a):
    if a.init:
        # AMCL 이 구독 시작 + map->odom TF 가 나올 때까지 반복 발행
        t0 = time.time()
        sent = 0
        while rclpy.ok() and time.time() - t0 < 60:
            if node.count_subscribers('/initialpose') > 0:
                node.send_initialpose(*a.init)
                sent += 1
            t1 = time.time()
            while time.time() - t1 < 0.5:
                rclpy.spin_once(node, timeout_sec=0.05)
            if sent >= 2 and node.tfb.can_transform('map', 'odom', Time()):
                break
        ui.ok(f'초기 pose 설정 완료 ({sent}회 발행)')
    # TF/스캔/첫 계획 준비
    t0 = time.time()
    while rclpy.ok() and (node.plan is None) and time.time() - t0 < 30:
        node.update_m2o()
        rclpy.spin_once(node, timeout_sec=0.05)
    if a.go:
        ui.ready('(--go: 바로 출발)')
    elif a.enter:                      # 통합 실행(exam.py): 엔터로 출발
        ui.ready('엔터')

        def wait_enter():
            try:
                input()
            except EOFError:
                return
            node.go = True
        threading.Thread(target=wait_enter, daemon=True).start()
    else:                              # 단계별 실행: 다른 터미널에서 출발 명령 실행
        ui.ready('python3 src/drive/go.py')
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    finally:
        node.go = False
        ex.shutdown(timeout_sec=0.5)


if __name__ == '__main__':
    main()
