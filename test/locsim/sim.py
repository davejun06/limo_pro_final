"""오프라인 위치추정 비교: 덕트 트랙 정답 형상 + Pro 라이다 광선추적 + 오차 있는 odom.

  python3 sim.py SCENARIO [--speed 1.0] [--laps 2] [--seeds 3]
SCENARIO: clean | warp | people | init | kidnap
"""
import argparse
import math
import os
import sys
import time

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

REAL = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'localization'))
DUCT = '/home/davejun06/LIMO_GAZEBO/limo_pro/src/limo_ros2/limo_car/worlds/duct'
sys.path.insert(0, REAL)
sys.path.insert(0, DUCT)
import make_duct_track as mdt  # noqa: E402
import scan_match_filter as sm  # noqa: E402

FREE = [None]
OUT = os.path.dirname(os.path.abspath(__file__))
FINE = 0.01
LX = 0.103


def build_world():
    xs, ys, ws, nx, ny, L = mdt.centerline()
    cyl = []
    for side in (+1, -1):
        cyl += mdt.ducts(*mdt.boundary(xs, ys, ws, nx, ny, side))
    allx = [c[0] for c in cyl]
    ally = [c[1] for c in cyl]
    pad = 3.0
    room = (min(allx) - pad, max(allx) + pad, min(ally) - pad, max(ally) + pad)
    ox, oy = room[0] - 0.2, room[2] - 0.2
    W = int((room[1] - room[0] + 0.4) / FINE)
    H = int((room[3] - room[2] + 0.4) / FINE)
    occ = np.zeros((H, W), bool)
    yy, xx = np.mgrid[0:H, 0:W]
    for (cx, cy, yaw, r, ln) in cyl:
        i0, i1 = int((cy - oy - 0.3) / FINE), int((cy - oy + 0.3) / FINE)
        j0, j1 = int((cx - ox - 0.3) / FINE), int((cx - ox + 0.3) / FINE)
        X = ox + (xx[i0:i1, j0:j1] + 0.5) * FINE - cx
        Y = oy + (yy[i0:i1, j0:j1] + 0.5) * FINE - cy
        c, s = math.cos(yaw), math.sin(yaw)
        u, v = c * X + s * Y, -s * X + c * Y
        occ[i0:i1, j0:j1] |= (np.abs(u) <= ln / 2) & (np.abs(v) <= r)
    x0, x1, y0, y1 = room
    X = ox + (xx + 0.5) * FINE
    Y = oy + (yy + 0.5) * FINE
    occ |= ((np.abs(X - x0) < 0.05) | (np.abs(X - x1) < 0.05)) & (Y > y0 - 0.05) & (Y < y1 + 0.05)
    occ |= ((np.abs(Y - y0) < 0.05) | (np.abs(Y - y1) < 0.05)) & (X > x0 - 0.05) & (X < x1 + 0.05)
    return occ, ox, oy, (xs, ys, ws, nx, ny, L)


class Ray:
    def __init__(self, occ, ox, oy):
        self.D = (distance_transform_edt(~occ) * FINE).astype(np.float32)
        self.ox, self.oy = ox, oy

    def cast(self, px, py, ang, rmax=12.0, circles=()):
        t = np.full(ang.shape, 0.02)
        ca, sa = np.cos(ang), np.sin(ang)
        done = np.zeros(ang.shape, bool)
        for _ in range(120):
            X, Y = px + t * ca, py + t * sa
            r = ((Y - self.oy) / FINE).astype(int)
            c = ((X - self.ox) / FINE).astype(int)
            ok = (r >= 0) & (r < self.D.shape[0]) & (c >= 0) & (c < self.D.shape[1])
            d = np.full(ang.shape, 1.0, np.float32)
            d[ok] = self.D[r[ok], c[ok]]
            hit = d < 0.006
            done |= hit
            t = np.where(done, t, t + np.maximum(d, 0.005))
            if done.all() or (t > rmax).all():
                break
        t = np.where(done, t, np.inf)
        for (cx, cy, cr) in circles:                 # 원(사람·박스) 해석적 교차
            fx, fy = px - cx, py - cy
            b = fx * ca + fy * sa
            cc = fx * fx + fy * fy - cr * cr
            disc = b * b - cc
            m = disc >= 0
            tc = np.where(m, -b - np.sqrt(np.where(m, disc, 0)), np.inf)
            tc = np.where(tc > 0, tc, np.inf)
            t = np.minimum(t, tc)
        return t


def make_map(occ, ox, oy, res=0.025, warp=0.0, seed=7):
    k = int(round(res / FINE * 1000)) / 1000
    H = int(occ.shape[0] * FINE / res)
    W = int(occ.shape[1] * FINE / res)
    yy, xx = np.mgrid[0:H, 0:W]
    X = ox + (xx + 0.5) * res
    Y = oy + (yy + 0.5) * res
    if warp > 0:                       # 매핑 오차 흉내: 부드러운 변위장 (최대 약 warp m)
        rng = np.random.default_rng(seed)
        for arr in (X, Y):
            f = gaussian_filter(rng.standard_normal((H // 40 + 2, W // 40 + 2)), 1.0)
            f = f / np.abs(f).max() * warp
            arr += map_coordinates(f, [yy / 40.0, xx / 40.0], order=3, mode='nearest')
    # res 칸 안에 정답 벽이 조금이라도 있으면 점유 (거친 격자 최대 풀링 흉내)
    Df = distance_transform_edt(~occ) * FINE
    d = map_coordinates(Df, [(Y - oy) / FINE - 0.5, (X - ox) / FINE - 0.5], order=1, mode='nearest')
    occm = d < res * 0.5
    return occm


def free_mask(occm, ox, oy, res, geo):
    """실제 매핑처럼: 트랙 안(덕트 사이)만 흰 칸, 덕트 너머는 미관측."""
    from scipy.spatial import cKDTree
    xs, ys, ws = geo[0], geo[1], geo[2]
    H, W = occm.shape
    yy, xx = np.mgrid[0:H, 0:W]
    q = np.stack([ox + (xx.ravel() + 0.5) * res, oy + (yy.ravel() + 0.5) * res], 1)
    d, i = cKDTree(np.stack([xs, ys], 1)).query(q)
    return ((d < ws[i] / 2 + 0.05).reshape(H, W)) & ~occm


def trajectory(geo, speed, laps, dt=0.02):
    xs, ys, ws, nx, ny, L = geo
    s = np.arange(0, laps * L, speed * dt)
    sp = s % L
    ds = 0.05
    i = sp / ds
    off = 0.25 * np.sin(2 * np.pi * s / 7.0) * np.clip(np.interp(i, np.arange(len(ws)), ws) - 1.0, 0, 0.5) / 0.5
    X = np.interp(i, np.arange(len(xs)), xs, period=len(xs)) + off * np.interp(i, np.arange(len(nx)), nx, period=len(nx))
    Y = np.interp(i, np.arange(len(ys)), ys, period=len(ys)) + off * np.interp(i, np.arange(len(ny)), ny, period=len(ny))
    X, Y = gaussian_filter(X, 3, mode='nearest'), gaussian_filter(Y, 3, mode='nearest')
    th = np.unwrap(np.arctan2(np.gradient(Y), np.gradient(X)))
    t = np.arange(len(X)) * dt
    return t, X, Y, th


def wheel_odom(t, X, Y, th, rng):
    dt = t[1] - t[0]
    v = np.hypot(np.diff(X), np.diff(Y)) / dt
    w = np.diff(th) / dt
    vm = v * 1.03 + 0.01 * rng.standard_normal(v.size)
    wm = w * 0.96 + 0.004 + 0.01 * rng.standard_normal(w.size)
    o = np.zeros((len(t), 3))
    for k in range(len(v)):
        o[k + 1, 2] = o[k, 2] + wm[k] * dt
        o[k + 1, 0] = o[k, 0] + vm[k] * dt * math.cos(o[k, 2] + 0.5 * wm[k] * dt)
        o[k + 1, 1] = o[k, 1] + vm[k] * dt * math.sin(o[k, 2] + 0.5 * wm[k] * dt)
    return o


# ---------------- 원본 PF 어댑터 ----------------
class OrigPF:
    """원본 localizer.py의 motion/measure/resample/estimate를 그대로 호출한다(ROS 부분만 뺌)."""

    def __init__(self, occ_map, res, ox, oy, x0, seed):
        # 원본 PF 는 limo_pro_real 에서 빠졌다 → 백업 폴더에서 불러온다
        orig = os.environ.get('ORIG', os.path.normpath(os.path.join(REAL, '..', '..', '..', 'limo_pro_real_orig_backup')))
        sys.path.insert(0, os.path.join(orig, 'scripts', 'real'))
        import localizer as lz
        self.lz = lz
        o = lz.Localizer.__new__(lz.Localizer)
        o.dist = np.minimum(distance_transform_edt(~occ_map) * res, lz.D_MAX).astype(np.float32)
        o.res, o.ox, o.oy = res, ox, oy
        o.H, o.W = o.dist.shape
        o.rng = np.random.default_rng(seed)
        n = lz.N_PART
        o.p = np.column_stack([x0[0] + 0.10 * o.rng.standard_normal(n), x0[1] + 0.10 * o.rng.standard_normal(n),
                               x0[2] + math.radians(5) * o.rng.standard_normal(n)])
        o.w = np.full(n, 1.0 / n)
        self.o = o
        self.score = 0

    def step(self, u, pts):
        o, lz = self.o, self.lz
        o.motion(u)
        if len(pts) >= 10:
            sel = np.linspace(0, len(pts) - 1, min(lz.N_BEAMS, len(pts))).astype(int)
            ll, hit = o.measure(pts[sel])
            lw = np.log(o.w + 1e-300) + ll
            lw -= lw.max()
            o.w = np.exp(lw)
            o.w /= o.w.sum()
            self.score = float((hit * o.w).sum())
            if 1.0 / (o.w ** 2).sum() < lz.N_PART / 2:
                o.resample()
        return o.estimate()


class NewSM:
    def __init__(self, occ_map, res, ox, oy, x0, **kw):
        self.df = sm.DistanceField(occ_map, res, ox, oy, free=FREE[0])
        self.f = sm.ScanMatchFilter(self.df, x0, **kw)
        self.states = {}

    def step(self, u, pts):
        self.f.predict(u)
        st = self.f.update(pts)
        self.states[st] = self.states.get(st, 0) + 1
        self.score = self.f.score
        return self.f.x.copy()


def people_at(tt, geo):
    """사람 6명(트랙 가로질러 왕복) + 정지 박스 2개(트랙 안, 지도에 없음) + 바깥 구경꾼 4명."""
    xs, ys, ws, nx, ny, L = geo
    n = len(xs)
    out = []
    for k, frac in enumerate([0.08, 0.22, 0.37, 0.52, 0.68, 0.85]):
        i = int(frac * n)
        ph = math.sin(2 * math.pi * tt / (6 + k)) * (ws[i] / 2 - 0.15)
        out.append((xs[i] + nx[i] * ph, ys[i] + ny[i] * ph, 0.15))
    for frac, side in ((0.30, 1), (0.60, -1)):
        i = int(frac * n)
        o = side * (ws[i] / 2 - 0.25)
        out.append((xs[i] + nx[i] * o, ys[i] + ny[i] * o, 0.15))
    for frac in (0.15, 0.45, 0.75, 0.95):
        i = int(frac * n)
        o = ws[i] / 2 + 0.6
        out.append((xs[i] + nx[i] * o, ys[i] + ny[i] * o, 0.2))
    return out


def run(scn, speed, laps, seeds, verbose=True):
    occ, ox, oy, geo = build_world()
    ray = Ray(occ, ox, oy)
    res = 0.025
    occ_map = make_map(occ, ox, oy, res, warp=0.06 if scn == 'warp' else 0.0)
    FREE[0] = free_mask(occ_map, ox, oy, res, geo)
    t, X, Y, th = trajectory(geo, speed, laps)
    ang = np.radians(-110) + np.arange(248) * np.radians(220) / 247
    results = {}
    for seed in range(seeds):
        rng = np.random.default_rng(100 + seed)
        od = wheel_odom(t, X, Y, th, rng)
        x0 = np.array([X[0], Y[0], th[0]])
        init = x0.copy()
        if scn == 'init':
            init = x0 + np.array([0.3, -0.25, math.radians(12)])
        algs = {'orig_pf': OrigPF(occ_map, res, ox, oy, init, seed), 'new_sm': NewSM(occ_map, res, ox, oy, init)}
        if scn == 'init':
            algs['new_sm'].f.reset(init, 0.3, math.radians(15), search=True)   # = /initialpose
        err = {k: [] for k in algs}
        tim = {k: 0.0 for k in algs}
        tmax = {k: 0.0 for k in algs}
        last = {k: od[0] for k in algs}
        kid_t = 30.0
        gt_shift = np.zeros(3)
        for k in range(0, len(t), 5):            # 10 Hz 스캔
            tt = t[k]
            gx, gy, gth = X[k], Y[k], th[k]
            if scn == 'kidnap' and tt >= kid_t:
                # 30 s에 차를 들어 1.0 m 앞·10° 돌려 놓음 (odom은 모름) → 이후 정답 궤적을 그만큼 앞선 시간으로 바꿈
                k2 = min(len(t) - 1, k + int(1.0 / speed / (t[1] - t[0])))
                gx, gy, gth = X[k2], Y[k2], th[k2]
            circles = people_at(tt, geo) if scn == 'people' else ()
            lxw, lyw = gx + LX * math.cos(gth), gy + LX * math.sin(gth)
            r = ray.cast(lxw, lyw, gth + ang, circles=circles)
            r = r + 0.015 * rng.standard_normal(r.size)
            ok = np.isfinite(r) & (r > 0.1) & (r < 12)
            pts = np.stack([LX + r[ok] * np.cos(ang[ok]), r[ok] * np.sin(ang[ok])], 1)
            for name, alg in algs.items():
                u = sm.relative(last[name], od[k])
                if k > 0 and math.hypot(u[0], u[1]) < 0.03 and abs(u[2]) < math.radians(2):
                    continue
                last[name] = od[k]
                t0 = time.perf_counter()
                e = alg.step(u, pts)
                dt_ = time.perf_counter() - t0
                tim[name] += dt_
                tmax[name] = max(tmax[name], dt_)
                # 오차: 정답 경로 접선 기준 진행/옆
                dx, dy = e[0] - gx, e[1] - gy
                c, s = math.cos(gth), math.sin(gth)
                err[name].append((tt, c * dx + s * dy, -s * dx + c * dy, sm.wrap(e[2] - gth), alg.score))
        for name in algs:
            E = np.array(err[name])
            if scn in ('init', 'kidnap'):
                Em = E[E[:, 0] > (kid_t + 3 if scn == 'kidnap' else 3)]
            else:
                Em = E
            tot = np.hypot(Em[:, 1], Em[:, 2])
            row = (tot.mean(), np.percentile(tot, 95), tot.max(), np.abs(Em[:, 2]).mean(), np.abs(Em[:, 1]).mean(),
                   np.degrees(np.abs(Em[:, 3]).max()), Em[:, 4].mean(), 1000 * tim[name] / len(E), 1000 * tmax[name])
            results.setdefault(name, []).append(row)
            if scn == 'kidnap':
                late = E[E[:, 0] > kid_t]
                bad = np.hypot(late[:, 1], late[:, 2]) > 0.2
                rec = late[np.argmax(~bad), 0] - kid_t if (~bad).any() else float('nan')
                results.setdefault(name + '_rec', []).append(rec)
            np.save(os.path.join(OUT, f'err_{scn}_{name}_{seed}.npy'), E)
        if verbose:
            print(f'seed {seed} done', flush=True)
        if scn == 'kidnap':
            print({k: v for k, v in results.items() if k.endswith('_rec')})
        st = algs['new_sm'].states
        print('new_sm states', st, 'k=%.3f' % algs['new_sm'].f.k)
    print(f'\n== {scn}, {speed} m/s, {laps} laps, {seeds} seeds ==')
    print(f'{"":8s} {"평균":>6s} {"95%":>6s} {"최대":>6s} {"옆":>6s} {"진행":>6s} {"θmax°":>6s} {"점수":>5s} {"ms":>5s} {"max":>5s}')
    for name in ('orig_pf', 'new_sm'):
        R = np.array(results[name])
        m = R.mean(0)
        print(f'{name:8s} {m[0]:6.3f} {m[1]:6.3f} {R[:, 2].max():6.3f} {m[3]:6.3f} {m[4]:6.3f} {m[5]:6.1f} {m[6]:5.2f} {m[7]:5.1f} {R[:, 8].max():5.0f}')
    return results


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('scn')
    ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--laps', type=float, default=1)
    ap.add_argument('--seeds', type=int, default=2)
    a = ap.parse_args()
    run(a.scn, a.speed, a.laps, a.seeds)
