"""폐루프 local planner 비교: 원본 lattice(race_driver.Race) vs 새 corridor (같은 차량·컨트롤러·센서).

  python3 plansim.py SCENARIO SEED [--planner lattice|corridor|both] [--tmax 80]
SCENARIO: none | boxes2 | boxes3 | person | chair
- 세계: 덕트 트랙 정답 형상(test/locsim/sim.py) + 장애물(지도에는 없음). 위치는 정답(위치추정 오차 제외).
- 라이다: Pro ±110° 248점 10 Hz σ1.5 cm, 광선추적.
- 차량: 자전거 모델(WB 0.20, 최대 조향 0.41), 명령 지연 0.14 s, 조향 1차 지연 0.08 s, 속도 1차 지연 0.15 s.
- 컨트롤러: race_driver.control_step 의 pure pursuit 식 그대로 (40→50 Hz).
결과 한 줄: 완주 시간, 충돌(차체 직사각형 0.322×0.22가 장애물/벽에 닿은 횟수), 장애물·벽 최소 여유, 계획 시간, 좌우 뒤집기 수.
"""
import argparse
import math
import os
import sys
import time
import types

import numpy as np
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'test', 'locsim'))
for _d in ('common', 'local_path', 'control', 'limo_car', 'drive'):
    sys.path.insert(0, os.path.join(ROOT, 'src', _d))
os.environ.setdefault('NO_COLOR', '1')
# 원본(예전 lattice)은 limo_pro_real 에서 빠졌다 → 비교할 때만 백업 폴더에서 불러온다
ORIG = os.environ.get('ORIG', os.path.normpath(os.path.join(ROOT, '..', 'limo_pro_real_orig_backup')))
# 호스트에 scikit-image 없음: 원본 raceline.py 의 MCP 는 레이스라인 생성에만 써서 빈 모듈로 대신한다
if 'skimage' not in sys.modules:
    sk = types.ModuleType('skimage')
    skg = types.ModuleType('skimage.graph')
    skg.MCP_Geometric = None
    sk.graph = skg
    sys.modules['skimage'] = sk
    sys.modules['skimage.graph'] = skg

import sim as world  # noqa: E402
import corridor_planner as cor  # noqa: E402

MAP = os.path.join(HERE, 'map', 'duct.yaml')
LINE = os.environ.get('LINE', os.path.join(HERE, 'map', 'duct_raceline.csv'))
TRAJ = os.path.join(HERE, 'map', 'duct_traj.csv')
DT = 0.02
WB, STEER_MAX, LX = 0.20, 0.41, 0.103
BODY_L, BODY_W = 0.322, 0.22
DELAY = float(os.environ.get('DELAY', 0.14))          # 실제 차의 명령 지연(제어기 모델은 0.14 고정)
STEER_GAIN = float(os.environ.get('SGAIN', 1.0))      # 실제 조향 / 명령 조향 (보정 오차 흉내)


# ---------------- 세계 ----------------
def rect_mask(occ, ox, oy, cx, cy, yaw, sx, sy):
    res = world.FINE
    i0, i1 = int((cy - oy - 0.6) / res), int((cy - oy + 0.6) / res)
    j0, j1 = int((cx - ox - 0.6) / res), int((cx - ox + 0.6) / res)
    yy, xx = np.mgrid[i0:i1, j0:j1]
    X = ox + (xx + 0.5) * res - cx
    Y = oy + (yy + 0.5) * res - cy
    c, s = math.cos(yaw), math.sin(yaw)
    u, v = c * X + s * Y, -s * X + c * Y
    occ[i0:i1, j0:j1] |= (np.abs(u) <= sx / 2) & (np.abs(v) <= sy / 2)


def place(scn, seed, line, L):
    """장애물 목록: ('box', x, y, yaw, sx, sy) / ('leg', x, y, r) / 사람은 따로."""
    rng = np.random.default_rng(seed)
    s_ = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    T = np.gradient(line, axis=0)
    T /= np.hypot(T[:, 0], T[:, 1])[:, None]
    N = np.stack([-T[:, 1], T[:, 0]], 1)
    out = []
    if scn.startswith('boxes'):
        n = int(scn[-1])
        ss = []
        while len(ss) < n:
            s = rng.uniform(4.0, L - 4.0)
            if all(abs(s - q) > 5.0 for q in ss):
                ss.append(s)
        for s in sorted(ss):
            i = int(np.searchsorted(s_, s))
            o = rng.uniform(-0.15, 0.15)
            sz = rng.choice([0.30, 0.40])
            p = line[i] + N[i] * o
            out.append(('box', p[0], p[1], rng.uniform(0, math.pi / 2), sz, sz))
    elif scn == 'chair':
        for s in (8.0, 20.0, 33.0):
            i = int(np.searchsorted(s_, s))
            o = rng.uniform(-0.2, 0.2)
            c = line[i] + N[i] * o
            th = math.atan2(T[i, 1], T[i, 0]) + rng.uniform(0, 1.5)
            for dx, dy in ((-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)):
                out.append(('leg', c[0] + math.cos(th) * dx - math.sin(th) * dy,
                            c[1] + math.sin(th) * dx + math.cos(th) * dy, 0.012))
    return out


class Person:
    """차가 3 m 안에 오면 트랙을 가로질러 걷는 사람(원 r 0.18, 0.8 m/s). 여러 곳."""

    def __init__(self, line, L, seed):
        rng = np.random.default_rng(seed)
        s_ = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
        T = np.gradient(line, axis=0)
        T /= np.hypot(T[:, 0], T[:, 1])[:, None]
        self.spots = []
        for s in (6.0 + rng.uniform(0, 2), 18.0 + rng.uniform(0, 2), 31.0 + rng.uniform(0, 2)):
            i = int(np.searchsorted(s_, s))
            n = np.array([-T[i, 1], T[i, 0]])
            side = rng.choice([-1, 1])
            self.spots.append(dict(i=i, p0=line[i] - side * n * 1.1, d=side * n, t0=None))

    def circles(self, t, car):
        out = []
        for sp in self.spots:
            if sp['t0'] is None and np.hypot(*(car - sp['p0'])) < 3.0:
                sp['t0'] = t
            if sp['t0'] is not None:
                w = min((t - sp['t0']) * 0.8, 2.2)
                p = sp['p0'] + sp['d'] * w
                out.append((p[0], p[1], 0.18))
        return out


# ---------------- 원본 lattice 어댑터 ----------------
class LatticeAdapter:
    def __init__(self, line):
        if not os.path.isdir(ORIG):
            raise SystemExit(f'원본 백업 없음: {ORIG} (lattice 비교 불가)')
        for sub in ('real', 'race'):
            sys.path.insert(0, os.path.join(ORIG, 'scripts', sub))
        import race_driver as rd
        from robot_profile import load_profile
        from raceline import GridMap
        prof = load_profile('limo_pro')
        rd.NO_SLOW = True
        rd.V_MAX = 1.0
        rd.PROF = prof
        rd.WB = 0.20
        rd.REAR = 0.10
        rd.K_MAX = math.tan(0.9 * 0.41) / 0.20
        rd.M2O_TAU = 0.5
        self.rd = rd
        r = rd.Race.__new__(rd.Race)
        r.a = types.SimpleNamespace(global_only=False, odom=False)
        traj = np.loadtxt(TRAJ, delimiter=',', skiprows=1)[:, :2]
        r.m = GridMap(MAP, traj, drop_blobs=True, unknown_free=True)
        r.blob_pts = np.zeros((0, 2))
        # = limo_race.planner_base.RaceBase.set_line (ROS 패키지 import 없이)
        from scipy.interpolate import CubicSpline
        from raceline import curvature  # (원본)
        Q = np.vstack([line, line[:1]])
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(Q, axis=0).T))])
        r.L = s[-1]
        r.cs = CubicSpline(s, Q, bc_type='periodic')
        r.ds = 0.05
        r.s = np.arange(0, r.L, r.ds)
        r.R = r.cs(r.s)
        d1 = r.cs(r.s, 1)
        r.T = d1 / np.hypot(d1[:, 0], d1[:, 1])[:, None]
        r.N = np.stack([-r.T[:, 1], r.T[:, 0]], 1)
        r.kap = curvature(r.R)
        r.n = len(r.s)
        r.man = None
        r.obs, r.virt, r.raw = [], [], []
        r.raw_dt = None
        r.dyn = None
        r.obs_P = np.zeros((0, 2))
        r.tight_static = False
        r.prev_o = None
        r.sides = []
        r.idx = None
        r.go = True
        r.v_meas = 0.0
        r.blocked_t = None
        r.stat = {}
        r.m2o = np.zeros(3)
        r.pub_path = types.SimpleNamespace(publish=lambda m: None)
        r.to_path = lambda P: None
        r.plan = None
        r.try_maneuver = lambda *a: False
        r.cp = None                      # 예전 lattice 경로로 실행
        self.r = r
        self.t = 0.0
        self.pose = (0, 0, 0)
        self.laser = (0, 0, 0)
        rd.Race.now = lambda s_: self.t
        rd.Race.pose = lambda s_: self.pose
        ad = self

        class FakeTF:
            def lookup_transform(self, a, b, st, timeout=None):
                x, y, th = ad.laser
                tr = types.SimpleNamespace(translation=types.SimpleNamespace(x=x, y=y, z=0.0),
                                           rotation=types.SimpleNamespace(x=0.0, y=0.0, z=math.sin(th / 2), w=math.cos(th / 2)))
                return types.SimpleNamespace(transform=tr)
        r.tfb = FakeTF()
        self.name = 'lattice'

    def scan(self, t, pose, laser, ang, rng):
        self.t = t
        self.laser = laser
        msg = types.SimpleNamespace(ranges=np.where(np.isfinite(rng), rng, 0.0).tolist(), angle_min=float(ang[0]),
                                    angle_increment=float(ang[1] - ang[0]), range_min=0.01, range_max=64.0,
                                    header=types.SimpleNamespace(stamp=None, frame_id='laser_link'))
        from rclpy.time import Time
        orig = Time.from_msg
        self.rd.Time.from_msg = staticmethod(lambda m: None)
        try:
            self.r.on_scan(msg)
        finally:
            self.rd.Time.from_msg = orig

    def plan(self, t, pose, v_meas):
        self.t, self.pose = t, pose
        self.r.v_meas = v_meas
        self.r.plan_step()
        pl = self.r.plan
        st = self.r.stat
        return (None if pl is None else dict(P=pl['P'], v=pl['v'], tight=pl['tight'])), st


class CorridorAdapter:
    def __init__(self, line):
        from map_grid import GridMap
        traj = np.loadtxt(TRAJ, delimiter=',', skiprows=1)[:, :2]
        self.m = GridMap(MAP, traj, drop_blobs=True, unknown_free=True)
        prm = cor.Params()
        for k_, v_ in __import__('json').loads(os.environ.get('CPRM', '{}')).items():
            setattr(prm, k_, v_)
        self.pl = cor.CorridorPlanner(line, self.m.clear, prm)
        self.og = cor.ObstacleGrid(self.m.clear, self.pl.near_line)
        self.name = 'corridor'

    def scan(self, t, pose, laser, ang, rng):
        self.og.update(t, laser, ang, rng, float(ang[1] - ang[0]))

    def plan(self, t, pose, v_meas):
        self.pl.set_obstacles(self.og.points())
        out = self.pl.plan(*pose, v_meas)
        st = dict(self.pl.stat)
        if out is None:
            return None, st
        return dict(P=out['P'], v=out['v'], tight=np.ones(len(out['P']))), st


# ---------------- 컨트롤러 (race_driver.control_step 와 같은 식) ----------------
def pure_pursuit(pl, st, x, y, yaw, v_meas, rear=0.10, kmax=math.tan(0.9 * 0.41) / 0.20, a_lat=2.2):
    if pl is None or len(pl['P']) < 3:
        return 0.0, 0.0
    P, v = pl['P'], pl['v']
    rx, ry = x - rear * math.cos(yaw), y - rear * math.sin(yaw)
    d = np.hypot(P[:, 0] - rx, P[:, 1] - ry)
    ic = int(np.argmin(d))
    vref = float(v[min(ic + 2, len(v) - 1)])
    ld = float(np.clip(0.25 + 0.55 * max(abs(v_meas), vref * 0.8), 0.35, 0.85))
    tmin = float(pl['tight'][ic:ic + 25].min()) if ic < len(P) - 1 else 1.0
    ld = max(0.22 if st.get('tight') else 0.28, ld * (0.6 + 0.4 * tmin))
    far = np.where((d >= ld) & (np.arange(len(P)) > ic))[0]
    it = int(far[0]) if len(far) else len(P) - 1
    tx, ty = P[it]
    al = math.atan2(ty - ry, tx - rx) - yaw
    Ld = max(math.hypot(tx - rx, ty - ry), 0.2)
    kap = max(-kmax, min(kmax, 2 * math.sin(al) / Ld))
    vcmd = min(vref, math.sqrt(a_lat / max(abs(kap), 1e-3)))
    if abs(math.atan2(math.sin(al), math.cos(al))) > 1.4:
        vcmd = min(vcmd, 0.3)
    return vcmd, kap


# ---------------- 실행 ----------------
def run(scn, seed, planner, tmax=80.0, verbose=False, ctrl='pp'):
    occ, ox, oy, geo = world.build_world()
    line = np.loadtxt(LINE, delimiter=',', skiprows=1)
    s_ = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.vstack([line, line[:1]]), axis=0).T))])
    L = s_[-1]
    obs = place(scn, seed, line, L)
    occ_w = occ.copy()
    legs = []
    for o in obs:
        if o[0] == 'box':
            rect_mask(occ_w, ox, oy, *o[1:])
        else:
            legs.append((o[1], o[2], o[3]))
    ray = world.Ray(occ_w, ox, oy)
    Dwall = distance_transform_edt(~occ) * world.FINE
    occ_o = occ_w & ~occ
    Dobs = distance_transform_edt(~occ_o) * world.FINE if occ_o.any() else None
    person = Person(line, L, seed) if scn == 'person' else None
    ad = LatticeAdapter(line) if planner == 'lattice' else CorridorAdapter(line)
    ang = np.radians(-110) + np.arange(248) * np.radians(220) / 247
    rng = np.random.default_rng(1000 + seed)
    # 차량 상태: 출발 = 레이스라인 0번 점, 접선 방향
    th0 = math.atan2(line[1, 1] - line[0, 1], line[1, 0] - line[0, 0])
    x, y, yaw, v, dl = line[0, 0], line[0, 1], th0, 0.0, 0.0
    q = []                       # 명령 지연 큐
    pl, st = None, {}
    prog, last_i = 0.0, 0
    kd = __import__('scipy.spatial', fromlist=['cKDTree']).cKDTree(line)
    t = 0.0
    tplan = []
    hits, in_hit = 0, False
    cmin_o, cmin_w = 9.0, 9.0
    flips, side_prev = 0, {}
    stop_time = 0.0
    lap = None
    bx = np.array([[u, w] for u in np.linspace(-BODY_L / 2, BODY_L / 2, 9) for w in (-BODY_W / 2, BODY_W / 2)]
                  + [[u, w] for u in (-BODY_L / 2, BODY_L / 2) for w in np.linspace(-BODY_W / 2, BODY_W / 2, 6)])
    k = 0
    vcmd, kap = 0.0, 0.0
    dist, kh = 0.0, []
    trk = None
    if ctrl == 'lqr':
        import path_tracker
        trk = path_tracker.Tracker(WB, math.tan(0.9 * 0.41) / 0.20, 2.2, 0.10, delay=0.14, dt=DT,
                              **__import__('json').loads(os.environ.get('TRK', '{}')))
    eabs, eplan = [], []
    while t < tmax:
        circles = list(legs) + (person.circles(t, np.array([x, y])) if person else [])
        if k % 5 == 0:                                   # 10 Hz: 스캔 + 계획
            lxw, lyw = x + LX * math.cos(yaw), y + LX * math.sin(yaw)
            r = ray.cast(lxw, lyw, yaw + ang, circles=circles)
            r = r + 0.015 * rng.standard_normal(r.size)
            r = np.where((r > 0.1) & (r < 12), r, np.inf)
            ad.scan(t, (x, y, yaw), (lxw, lyw, yaw), ang, r)
            t0 = time.perf_counter()
            pl, st = ad.plan(t, (x, y, yaw), v)
            tplan.append(time.perf_counter() - t0)
            # 좌우 뒤집기: 상자마다, 5 m 앞까지 보이는 동안 계획 경로가 지나는 쪽
            if pl is not None:
                P = pl['P']
                for bi, o in enumerate(obs):
                    if o[0] != 'box':
                        continue
                    c = np.array(o[1:3])
                    dc = np.hypot(*(P - c).T)
                    j = int(np.argmin(dc))
                    if dc[j] > 1.5 or np.hypot(*(c - [x, y])) > 5.0 or j == 0:
                        continue
                    tng = P[min(j + 1, len(P) - 1)] - P[max(j - 1, 0)]
                    sd = np.sign(tng[0] * (c[1] - P[j, 1]) - tng[1] * (c[0] - P[j, 0]))
                    if bi in side_prev and sd != side_prev[bi]:
                        flips += 1
                    side_prev[bi] = sd
        if k % 1 == 0:                                   # 50 Hz 제어
            if trk is None:
                vcmd, kap = pure_pursuit(pl, st, x, y, yaw, v)
            else:
                vcmd, kap = trk.step(t, x, y, yaw, v, None if pl is None else pl['P'], None if pl is None else pl['v'])
        q.append((t + DELAY, vcmd, kap))
        while len(q) > 1 and q[1][0] <= t:
            q.pop(0)
        vc, kc = (q[0][1], q[0][2]) if q[0][0] <= t else (0.0, 0.0)
        dcmd = math.atan(WB * kc) * STEER_GAIN
        dl += (max(-STEER_MAX, min(STEER_MAX, dcmd)) - dl) * min(1.0, DT / 0.08)
        v += max(-1.8 * DT, min(2.0 * DT, (vc - v) * min(1.0, DT / 0.15)))
        dist += abs(v) * DT
        kh.append(kap)
        # 자전거 모델은 후륜축 기준: (x, y) = 차 중심(base_link), 후륜축 = 0.10 m 뒤
        rxa, rya = x - 0.10 * math.cos(yaw), y - 0.10 * math.sin(yaw)
        rxa += v * math.cos(yaw) * DT
        rya += v * math.sin(yaw) * DT
        yaw += v * math.tan(dl) / WB * DT
        x, y = rxa + 0.10 * math.cos(yaw), rya + 0.10 * math.sin(yaw)
        if pl is not None and k % 5 == 2:                # 계획 경로 대비 추종 오차(후륜축)
            import path_tracker as _tk
            eplan.append(abs(_tk.PathRef(pl['P'], pl['v']).project(rxa, rya)[1]))
        t += DT
        k += 1
        if abs(v) < 0.02 and t > 1.0:
            stop_time += DT
        # 진행
        dq, i = kd.query([x - 0.10 * math.cos(yaw), y - 0.10 * math.sin(yaw)])
        i = int(i)
        eabs.append(dq)
        dsg = s_[i] - s_[last_i]
        if dsg < -L / 2:
            dsg += L
        elif dsg > L / 2:
            dsg -= L
        prog += dsg
        last_i = i
        if prog >= L - 0.05 and lap is None:
            lap = t
            break
        # 충돌·여유
        c, s = math.cos(yaw), math.sin(yaw)
        B = np.stack([x + c * bx[:, 0] - s * bx[:, 1], y + s * bx[:, 0] + c * bx[:, 1]], 1)
        ii = ((B[:, 1] - oy) / world.FINE).astype(int)
        jj = ((B[:, 0] - ox) / world.FINE).astype(int)
        cw = float(Dwall[ii, jj].min())
        co = float(Dobs[ii, jj].min()) if Dobs is not None else 9.0
        for (cx_, cy_, cr) in circles:
            co = min(co, float((np.hypot(B[:, 0] - cx_, B[:, 1] - cy_) - cr).min()))
        cmin_w, cmin_o = min(cmin_w, cw), min(cmin_o, co)
        hit = min(cw, co) <= 0.0
        if hit and not in_hit:
            hits += 1
        in_hit = hit
    tp = np.array(tplan) * 1000
    return dict(ctrl=ctrl, eline=float(np.mean(eabs)), eplan=float(np.mean(eplan)), eplan_max=float(np.max(eplan)), scn=scn, seed=seed, planner=planner, lap=lap, prog=prog, hits=hits, cmin_o=cmin_o, cmin_w=cmin_w,
                flips=flips, stop=stop_time, dist=dist, kjit=float(np.sqrt(np.mean(np.diff(kh) ** 2)) / DT), pt_med=float(np.median(tp)), pt_max=float(tp.max()))


def fmt(r):
    lap = f'{r["lap"]:6.1f}s' if r['lap'] else f'DNF({r["prog"]:.0f}m)'
    return (f'{r["scn"]:7s} s{r["seed"]:<2d} {r["planner"]:9s} {r["ctrl"]:3s} 라인편차 {r["eline"]:.3f} 랩 {lap:>9s}  충돌 {r["hits"]}  여유 장애물 {r["cmin_o"]:5.2f} 벽 {r["cmin_w"]:5.2f}'
            f'  거리 {r["dist"]:5.1f} 조향흔들림 {r["kjit"]:5.1f}  뒤집기 {r["flips"]}  정지 {r["stop"]:4.1f}s  계획 {r["pt_med"]:5.1f}/{r["pt_max"]:5.0f} ms')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('scn')
    ap.add_argument('seed', type=int)
    ap.add_argument('--planner', default='both')
    ap.add_argument('--tmax', type=float, default=80.0)
    ap.add_argument('--ctrl', default='pp', help='pp(원본 pure pursuit) | lqr(새 tracker) | both')
    a = ap.parse_args()
    for p in (('lattice', 'corridor') if a.planner == 'both' else (a.planner,)):
        for c in (('pp', 'lqr') if a.ctrl == 'both' else (a.ctrl,)):
            print(fmt(run(a.scn, a.seed, p, a.tmax, ctrl=c)), flush=True)
