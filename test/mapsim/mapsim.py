"""오프라인 매핑 비교: 덕트 트랙 정답 형상 + Pro 라이다 광선추적 + 오차 있는 odom → 원본 loop_mapper vs 새 graph_slam.

  python3 mapsim.py SCENARIO [--seed 0] [--speed 0.4] [--png]
SCENARIO: clean | people | drift | stop_far | laps2
  clean    한 바퀴 + 출발점 근처에서 멈춤
  people   + 지나다니는 사람 6 + 트랙 안 박스 2 + 바깥 구경꾼 4 (locsim.people_at)
  drift    odom 오차 크게(v×1.03, ω×0.96, 편향 0.004 rad/s — 예전 시뮬 바퀴 odom). 나머지는 v×1.02, ω×0.985, 편향 0.001
  stop_far 한 바퀴의 90 %에서 멈춤(출발점에서 먼 곳 — 원본은 루프 보정 생략)
  laps2    두 바퀴
지표: 궤적(키프레임) 위치 오차 평균/최대, 지도 벽 칸의 정답 벽까지 거리 중앙값/90 %, 유령 벽(정답 벽에서 0.15 m 넘게 떨어진 벽 칸) 비율.
원본 loop_mapper 는 limo_pro_real 에서 빠졌다 → 백업 폴더(ORIG)에서 불러온다(rclpy 필요).
"""
import argparse
import math
import os
import sys
import time

import numpy as np
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
ORIG = os.environ.get('ORIG', os.path.normpath(os.path.join(ROOT, '..', 'limo_pro_real_orig_backup')))
sys.path.insert(0, os.path.join(ROOT, 'test', 'locsim'))
sys.path.insert(0, os.path.join(ROOT, 'src', 'mapping'))
import sim as world  # noqa: E402
import pose_graph_slam as gs  # noqa: E402

LX = 0.103
ANG = np.radians(-110) + np.arange(248) * np.radians(220) / 247


def wheel_odom(t, X, Y, th, rng, vs=1.03, ws=0.96, wb=0.004):
    dt = t[1] - t[0]
    v = np.hypot(np.diff(X), np.diff(Y)) / dt
    w = np.diff(th) / dt
    vm = v * vs + 0.01 * rng.standard_normal(v.size)
    wm = w * ws + wb + 0.01 * rng.standard_normal(w.size)
    o = np.zeros((len(t), 3))
    for k in range(len(v)):
        o[k + 1, 2] = o[k, 2] + wm[k] * dt
        o[k + 1, 0] = o[k, 0] + vm[k] * dt * math.cos(o[k, 2] + 0.5 * wm[k] * dt)
        o[k + 1, 1] = o[k, 1] + vm[k] * dt * math.sin(o[k, 2] + 0.5 * wm[k] * dt)
    return o


class OrigLoop:
    """원본 loop_mapper.LoopMapper 의 저장 단계(loop_close → correct → raster)를 같은 키프레임으로 호출."""

    def __init__(self):
        sys.path.insert(0, os.path.join(ORIG, 'scripts', 'real'))
        import loop_mapper as lm
        self.lm = lm
        self.o = object.__new__(lm.LoopMapper)
        self.o.kf = []

    def add(self, odom, lo, hits, miss):
        self.o.kf.append((odom[0], odom[1], odom[2], lo, hits, miss))

    def result(self):
        import io
        import contextlib
        P = self.o.poses()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            T, s = self.o.loop_close(P)
        if T is not None:
            P = self.o.correct(P, T, s)
        Lg, x0, y0 = self.o.raster(P)
        img = np.full(Lg.shape, 205, np.uint8)
        p = 1 - 1 / (1 + np.exp(Lg))
        img[(Lg != 0) & (p < 0.35)] = 254
        img[p > 0.65] = 0
        return P, img, x0, y0, ('생략' if T is None else '보정') + ' ' + buf.getvalue().strip().split('\n')[0][-60:]


def run(scn, seed=0, speed=0.4, png=False, verbose=True):
    occ, ox, oy, geo = world.build_world()
    ray = world.Ray(occ, ox, oy)
    Dw = distance_transform_edt(~occ) * world.FINE
    laps = {'laps2': 2.0, 'stop_far': 0.9}.get(scn, 1.0)
    t, X, Y, th = world.trajectory(geo, speed, laps)
    rng = np.random.default_rng(seed)
    if scn == 'drift':                                # 예전 시뮬 바퀴 odom 수준(한 바퀴 약 30°)
        od = wheel_odom(t, X, Y, th, rng, 1.03, 0.96, 0.004)
    else:                                             # 실차 EKF 수준(실습 기록: 한 바퀴 0.03~0.57 m, 0.6~1.9°)
        od = wheel_odom(t, X, Y, th, rng, 1.02, 0.985, 0.001)
    g0 = np.array([X[0], Y[0], th[0]])
    new = gs.GraphSLAM()
    orig = OrigLoop()
    gt_kf = []
    od_kf = []
    srng = np.random.default_rng(100 + seed)
    t0 = time.time()
    step = int(round(0.1 / (t[1] - t[0])))
    for k in range(0, len(t), step):
        gx, gy, gth = X[k], Y[k], th[k]
        circles = world.people_at(t[k], geo) if scn == 'people' else ()
        lxw, lyw = gx + LX * math.cos(gth), gy + LX * math.sin(gth)
        r = ray.cast(lxw, lyw, gth + ANG, circles=circles)
        r = r + 0.015 * srng.standard_normal(r.size)
        valid = np.isfinite(r) & (r > 0.05) & (r < 12.0)
        hits = np.stack([LX + r[valid] * np.cos(ANG[valid]), r[valid] * np.sin(ANG[valid])], 1)
        miss = ANG[~valid]
        if new.add(od[k], (LX, 0.0), hits, miss):
            orig.add(od[k], (LX, 0.0), hits, miss)
            gt_kf.append(gs.relative(g0, (gx, gy, gth)))
            od_kf.append(od[k].copy())
    t_run = time.time() - t0
    new.finish()
    t_fin = time.time() - t0 - t_run
    GT = np.array(gt_kf)
    OD = np.array(od_kf)

    def traj_err(P):
        e = np.hypot(P[:, 0] - GT[:, 0], P[:, 1] - GT[:, 1])
        return e.mean(), e.max()

    def map_err(img, x0, y0):
        rr, cc = np.nonzero(img == 0)
        if not len(rr):
            return 9, 9, 1
        px, py = x0 + (cc + 0.5) * gs.RES, y0 + (rr + 0.5) * gs.RES
        c, s = math.cos(g0[2]), math.sin(g0[2])
        wx, wy = g0[0] + c * px - s * py, g0[1] + s * px + c * py
        i = np.clip(((wy - oy) / world.FINE).astype(int), 0, Dw.shape[0] - 1)
        j = np.clip(((wx - ox) / world.FINE).astype(int), 0, Dw.shape[1] - 1)
        d = Dw[i, j]
        return float(np.median(d)), float(np.percentile(d, 90)), float((d > 0.15).mean())

    out = {}
    out['odom'] = (*traj_err(OD), None)
    Po, imgo, x0o, y0o, msg = orig.result()
    out['orig'] = (*traj_err(Po), map_err(imgo, x0o, y0o), msg)
    imgn, x0n, y0n, _, _ = new.raster()
    out['new'] = (*traj_err(new.poses()), map_err(imgn, x0n, y0n),
                  f'루프 {new.n_loop} (기각 {new.n_loop_rej}), 매칭 실패 {new.n_sm_fail}, 처리 {t_run:.1f}+{t_fin:.1f} s')
    out['_g'], out['_gt'] = new, GT
    if verbose:
        print(f'== {scn} s{seed}  키프레임 {len(GT)}  주행 {new.s:.1f} m')
        print(f'   odom            궤적 평균 {out["odom"][0]:.3f} 최대 {out["odom"][1]:.3f} m')
        for nm in ('orig', 'new'):
            a, b, (m50, m90, gh), info = out[nm]
            print(f'   {nm:5s}  궤적 평균 {a:.3f} 최대 {b:.3f} m | 벽 오차 중앙 {m50 * 100:.1f} cm 90% {m90 * 100:.1f} cm'
                  f' 유령 {gh * 100:.1f} % | {info}')
    if png:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(14, 7))
        for a_, (img, x0, y0, P, nm) in zip(ax, ((imgo, x0o, y0o, Po, 'orig'), (imgn, x0n, y0n, new.poses(), 'new'))):
            a_.imshow(img, origin='lower', cmap='gray', extent=[x0, x0 + img.shape[1] * gs.RES, y0, y0 + img.shape[0] * gs.RES])
            a_.plot(GT[:, 0], GT[:, 1], 'g-', lw=0.8)
            a_.plot(P[:, 0], P[:, 1], 'r-', lw=0.6)
            a_.set_title(nm)
        fig.savefig(os.path.join(HERE, f'map_{scn}_{seed}.png'), dpi=90)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('scn')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--speed', type=float, default=0.4)
    ap.add_argument('--png', action='store_true')
    a = ap.parse_args()
    run(a.scn, a.seed, a.speed, a.png)
