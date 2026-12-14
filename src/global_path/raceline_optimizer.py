#!/usr/bin/env python3
"""raceline_optimizer: 매핑 궤적 기반 최소곡률 global path 생성기 (ROS 불필요)

사용:
  python3 src/global_path/raceline_optimizer.py maps/real/NAME.yaml            # → NAME_raceline.csv, NAME_raceline.png
  python3 src/global_path/raceline_optimizer.py MAP.yaml OUT.csv --start X Y YAW --margin 0.30 --kmax 1.25

입력: 점유격자 지도(.yaml + .pgm), 매핑 때 한 바퀴 돈 궤적(NAME_traj.csv: x,y,yaw, 마지막 줄 = 출발 자세)
출력: x,y csv(0번 = 출발점, 진행 방향 순서), 오버레이 png(회색 지도, 파랑 = 궤적, 빨강 = 결과, 초록 = 출발)

알고리즘 (각 함수 위 설명 참고)
  1. 지도 → 통행 가능 칸, 벽까지 거리장                                 load_map / clearance_field
  2. 매핑 궤적 = 이미 닫힌 한 바퀴 → 등간격 재표본 + 평활                 reference_from_traj
  3. 각 점의 법선 방향으로 벽 여유(margin)를 지키는 구간 [lb, ub] 계산      corridor
  4. 구간 가운데로 옮기기를 반복 → 중앙선                                  center_line
  5. 중앙선 법선 오프셋 a 로 최적화 (곡률 ≈ κr + κr²·a + a″ 로 선형화, lb ≤ a ≤ ub), 곡선을 바꿔 가며 반복  optimize_line
     short(기본): 곡률 ≤ kmax 아래 최단 (2차 계획, SLSQP)       solve_short
     mincurv:     Σ곡률² 최소 (범위 제약 선형 최소제곱, BVLS)     solve_offsets
  6. 출발점 기준으로 회전·방향 맞춤, 검사(길이, 최대곡률, 최소 벽거리), 저장

참고: 루프 추출·장애물 회피 DP 방식의 원본 raceline.py(tjdalsrb0428-cloud/limo-roboracer)를 분석한 뒤,
기준선 출처와 최적화 방식을 바꿔 새로 작성했다.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import yaml
from PIL import Image, ImageDraw
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'common'))
import terminal_view as ui  # noqa: E402


# ───────────────────────── 1. 지도 ─────────────────────────
class TrackMap:
    """점유격자 지도. 좌표 변환과 '벽까지 거리' 조회를 맡는다.

    pgm 값: 0 = 벽, 254 = 빈칸, 205 = 미관측 (trinary). yaml 의 occupied/free_thresh 로 판정한다.
    """

    def __init__(self, yml):
        with open(yml) as f:
            meta = yaml.safe_load(f)
        img_path = meta['image']
        if not os.path.isabs(img_path):
            img_path = os.path.join(os.path.dirname(os.path.abspath(yml)), img_path)
        gray = np.asarray(Image.open(img_path).convert('L'), dtype=np.float64)
        if int(meta.get('negate', 0)):
            gray = 255.0 - gray
        p_occ = (255.0 - gray) / 255.0                       # 어두울수록 벽일 확률이 높다
        self.gray = gray.astype(np.uint8)
        self.occupied = p_occ > float(meta.get('occupied_thresh', 0.65))
        self.free = p_occ < float(meta.get('free_thresh', 0.25))
        self.res = float(meta['resolution'])
        self.origin = np.array(meta['origin'][:2], dtype=float)
        self.rows, self.cols = gray.shape
        self.dist = None                                      # clearance_field() 가 채운다

    # 이미지 행은 위에서 아래로, 월드 y 는 아래에서 위로 → 행 번호를 뒤집는다
    def to_cell(self, xy):
        xy = np.atleast_2d(xy)
        col = (xy[:, 0] - self.origin[0]) / self.res - 0.5
        row = (self.rows - 1) - ((xy[:, 1] - self.origin[1]) / self.res - 0.5)
        return row, col

    def to_world(self, row, col):
        x = self.origin[0] + (np.asarray(col) + 0.5) * self.res
        y = self.origin[1] + ((self.rows - 1 - np.asarray(row)) + 0.5) * self.res
        return np.stack([x, y], -1)

    def clearance(self, xy):
        """점(들)에서 가장 가까운 통행 불가 칸까지 거리 [m] (격자 사이는 선형 보간, 지도 밖 = 0)."""
        row, col = self.to_cell(xy)
        return ndimage.map_coordinates(self.dist, [row, col], order=1, mode='constant', cval=0.0)


def clearance_field(tm, traj_xy=None, drive_radius=0.25, close_iter=2):
    """통행 가능 칸을 정하고 거리변환으로 '벽까지 거리' 장을 만든다.

    - 미관측 칸은 통행 불가로 본다(보수적). 단, 빈칸 사이의 작은 미관측 구멍은 closing 으로 메운다.
    - 매핑 때 차가 실제로 지나간 곳(궤적 주변 drive_radius)은 벽이 아니면 통행 가능으로 확정한다.
    - 작은 물체(사람 등)를 지우지 않는다: 지우면 트랙 가운데 섬까지 지워질 위험이 있어서
      기준선 주변 일정 폭(corridor 의 half_width)만 보는 것으로 먼 물체의 영향을 막는다.
    """
    passable = tm.free.copy()
    passable |= ndimage.binary_closing(passable, iterations=close_iter) & ~tm.occupied
    if traj_xy is not None and len(traj_xy):
        row, col = tm.to_cell(traj_xy)
        mark = np.zeros_like(passable)
        r = np.clip(np.round(row).astype(int), 0, tm.rows - 1)
        c = np.clip(np.round(col).astype(int), 0, tm.cols - 1)
        mark[r, c] = True
        mark = ndimage.binary_dilation(mark, iterations=max(1, int(drive_radius / tm.res)))
        passable |= mark & ~tm.occupied
    tm.dist = ndimage.distance_transform_edt(passable) * tm.res
    return tm


# ───────────────────────── 2. 기준선 ─────────────────────────
def arc_length(P, closed=True):
    seg = np.diff(np.vstack([P, P[:1]]) if closed else P, axis=0)
    return np.concatenate([[0.0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])


def resample_loop(P, ds):
    """닫힌 곡선을 호 길이 기준 등간격(ds)으로 다시 찍는다. 반환: (점들, 둘레)."""
    s = arc_length(P, closed=True)
    total = s[-1]
    n = max(int(round(total / ds)), 8)
    t = np.linspace(0.0, total, n, endpoint=False)
    Q = np.vstack([P, P[:1]])
    return np.stack([np.interp(t, s, Q[:, 0]), np.interp(t, s, Q[:, 1])], 1), total


def smooth_loop(P, sigma_m, ds):
    return ndimage.gaussian_filter1d(P, max(sigma_m / ds, 1e-6), axis=0, mode='wrap')


def reference_from_traj(traj_xy, ds=0.1, max_gap=2.5, sigma=0.4):
    """매핑 궤적을 닫힌 기준선으로 만든다.

    매핑은 '한 바퀴 돌고 출발점 근처에서 멈춤'이라 궤적 자체가 이미 닫힌 고리다.
    끝이 출발점에서 max_gap 넘게 떨어져 있으면 한 바퀴가 아니므로 실패로 본다.
    한 바퀴를 넘겨 더 돈 경우는 끝부분에서 출발점에 가장 가까운 곳까지만 쓴다.
    """
    P = np.asarray(traj_xy, dtype=float)
    keep = np.concatenate([[True], np.hypot(*np.diff(P, axis=0).T) > 0.01])   # 정지 중 중복 점 제거
    P = P[keep]
    s = arc_length(P, closed=False)
    late = np.where(s > 0.6 * s[-1])[0]
    if len(late):
        j = late[np.argmin(np.hypot(*(P[late] - P[0]).T))]
        P = P[:j + 1]
    gap = float(np.hypot(*(P[-1] - P[0])))
    if len(P) < 10 or gap > max_gap:
        raise RuntimeError(f'궤적이 닫힌 한 바퀴가 아님 (점 {len(P)}개, 끝-출발 거리 {gap:.2f} m)')
    R, _ = resample_loop(P, ds)
    R, _ = resample_loop(smooth_loop(R, sigma, ds), ds)
    return R


def normals(P):
    """각 점의 왼쪽 법선(단위). 접선은 앞뒤 점의 중앙 차분(닫힌 곡선)."""
    t = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]
    return np.stack([-t[:, 1], t[:, 0]], 1)


# ───────────────────────── 3. 통로 폭 ─────────────────────────
def corridor(tm, P, N, margin, half_width=1.5, step=0.02, search=0.6, fence=None, keep_current=False):
    """각 점에서 법선을 따라 '벽 여유 ≥ margin' 인 연속 구간 [lb, ub] (법선 오프셋, m).

    구간은 점 근처(±search)에서 벽과 가장 먼 위치를 씨앗으로 잡고 양쪽으로 넓힌다
    → 섬 건너편 같은 떨어진 빈 공간으로 건너뛰지 않는다.
    씨앗조차 margin 미만이면(통로가 2·margin 보다 좁음) 구간을 그 한 점으로 고정하고 tight 로 표시한다.
    keep_current=True 면 현재 위치(오프셋 0)가 여유를 지키는 한 그곳을 씨앗으로 쓴다(최적화 반복용):
    섬 끝처럼 '가장 먼 곳'이 점마다 다른 쪽으로 튀는 곳에서 구간이 현재 위치를 벗어나 튀는 것을 막는다.
    """
    ts = np.arange(-half_width, half_width + 1e-9, step)
    pts = P[:, None, :] + N[:, None, :] * ts[None, :, None]           # (n, m, 2)
    d = tm.clearance(pts.reshape(-1, 2)).reshape(len(P), len(ts))
    if fence is not None:                                  # 가상 벽: 중앙선에서 너무 멀어지는 곳도 '벽'으로 본다
        d = np.minimum(d, fence(pts.reshape(-1, 2)).reshape(d.shape) + margin)
    near = np.abs(ts) <= search
    zero = int(np.argmin(np.abs(ts)))
    lb = np.empty(len(P))
    ub = np.empty(len(P))
    tight = np.zeros(len(P), bool)
    for i in range(len(P)):
        if keep_current and d[i, zero] >= margin:
            seed = zero
        else:
            seed = np.flatnonzero(near)[np.argmax(d[i, near])]
        if d[i, seed] < margin:
            lb[i] = ub[i] = ts[seed]
            tight[i] = True
            continue
        ok = d[i] >= margin
        lo = seed
        while lo > 0 and ok[lo - 1]:
            lo -= 1
        hi = seed
        while hi < len(ts) - 1 and ok[hi + 1]:
            hi += 1
        lb[i], ub[i] = ts[lo], ts[hi]
    return lb, ub, tight


def center_line(tm, R, margin, ds, iters=6, gain=0.5, sigma_off=0.5):
    """기준선을 통로 가운데로 옮기는 것을 반복한다(궤적이 한쪽 벽에 붙어 있었어도 중앙에서 시작).

    섬 끝처럼 법선이 벽 끝을 스치는 곳은 통로 구간이 점마다 크게 튄다. 그대로 옮기면 선이 자기 자신을
    넘어 작은 고리가 생기고, 고리는 법선 방향 최적화로 풀 수 없다(곡률 폭주).
    → 옮길 양(구간 가운데 오프셋)을 호 길이 방향으로 평활(sigma_off)하고, 한 번에 gain 만큼만 옮긴다.
    """
    for _ in range(iters):
        N = normals(R)
        lb, ub, _ = corridor(tm, R, N, margin)
        shift = ndimage.gaussian_filter1d((lb + ub) / 2, sigma_off / ds, mode='wrap')
        R, _ = resample_loop(R + N * (gain * shift)[:, None], ds)
        R, _ = resample_loop(smooth_loop(R, 0.2, ds), ds)
    return R


# ───────────────────────── 5. 최소곡률 ─────────────────────────
def second_diff(n, ds):
    """닫힌 곡선용 2차 미분 행렬: (a[i-1] - 2a[i] + a[i+1]) / ds² (희소)."""
    I = sparse.identity(n, format='csr')
    fwd = sparse.csr_matrix((np.ones(n), (np.arange(n), (np.arange(n) + 1) % n)), shape=(n, n))
    return (fwd - 2 * I + fwd.T) / ds ** 2


def solve_blend(P, N, lb, ub, ds, lam, w_reg=1e-4):
    """'휨 에너지 + λ·길이' 를 최소화하는 오프셋 a 를 한 번 푼다 (범위 제약 볼록 2차식).

    곡률   κ(a) ≈ κr + K·a,   K = D2 + diag(κr²)                  (solve_offsets 와 같은 선형화)
    길이   L(a) ≈ Σ (1 - κr·a) ds + ½ Σ a′² ds                    (안쪽으로 붙을수록 짧고, 흔들수록 길다)
      min  ds·‖κr + K a‖²  +  λ·[ ½ aᵀ G a - ds·κr·a ]  +  w_reg‖a‖²,    lb ≤ a ≤ ub
         = ½ aᵀ H a + gᵀ a   (H = 2ds·KᵀK + λG + 2w_reg·I,  g = 2ds·Kᵀκr - λ·ds·κr)
    H 는 띠 행렬(앞뒤 2칸 + 닫힌 고리 모서리)이라 희소 행렬로 두고, 범위 제약 준뉴턴법(L-BFGS-B)으로 푼다.
    (처음에는 조밀 촐레스키 + BVLS 였는데, 둘레 48 m 트랙(484점)에서 15분을 넘겨 바꿨다. 결과는 같다)
    λ = 0 이면 최소곡률, 클수록 짧은 인코스.
    """
    from scipy.optimize import minimize
    n = len(P)
    kr = ndimage.uniform_filter1d(curvature(P), 5, mode='wrap')
    K = (second_diff(n, ds) + sparse.diags(kr ** 2)).tocsr()
    fwd = (sparse.eye(n, k=1) + sparse.eye(n, k=-(n - 1)) - sparse.eye(n)).tocsr()   # a′ ≈ (a[i+1] - a[i]) / ds
    G = (fwd.T @ fwd) / ds
    H = (2 * ds * (K.T @ K) + lam * G + 2 * w_reg * sparse.eye(n)).tocsr()
    g = 2 * ds * (K.T @ kr) - lam * ds * kr
    hi = np.maximum(ub, lb + 1e-6)
    x0 = np.clip(np.zeros(n), lb, hi)
    sc = 1.0 / max(1.0, abs(H.diagonal()).max())          # 크기 맞춤(수렴 판정이 절대값 기준)
    res = minimize(lambda a: (0.5 * a @ (H @ a) + g @ a) * sc, x0, jac=lambda a: (H @ a + g) * sc,
                   method='L-BFGS-B', bounds=list(zip(lb, hi)), options=dict(maxiter=5000, ftol=1e-15, gtol=1e-10))
    return np.clip(res.x, lb, ub)


def make_fence(C, max_dev):
    """중앙선 C 에서 max_dev 까지 남은 거리 함수(음수 = 바깥).

    열린 방처럼 한쪽 벽이 멀거나 없는 트랙에서는 통로 구간을 매번 현재 선 기준으로 다시 잡으면
    선이 계속 바깥으로 부푼다(길이 증가, 사람·가구 쪽으로 감). 이를 막는 울타리.
    """
    dense, _ = resample_loop(C, 0.02)
    tree = cKDTree(dense)
    return lambda xy: max_dev - tree.query(xy)[0]


def bending_energy(P, ds):
    """곡선의 '휨 에너지' Σ κ² ds (0.5 m 평균 곡률). 작을수록 부드럽다."""
    k = ndimage.uniform_filter1d(curvature(P), 5, mode='wrap')
    return float((k ** 2).sum() * ds)


def refine(tm, C, margin, ds, lam, iters=12, trust=0.4, max_dev=0.8, patience=3):
    """중앙선 C 에서 시작해 '풀기 → 새 곡선으로 다시 법선·통로 계산'을 반복(곡률 근사가 정확해진다).

    - 한 번에 움직이는 양은 ±trust 로 제한한다(신뢰 구간): 선형 근사는 법선이 그대로라고 가정하므로
      크게 움직이면 근사가 틀리고, 이웃 점끼리 엇갈려 고리가 생길 수 있다.
    - 수렴한 뒤에도 계속 돌리면 재표본 오차로 경계 밖에 걸친 점이 강제로 밀려 잔물결이 쌓인다
      → 반복마다 휨 에너지를 재서 가장 좋았던 곡선을 돌려주고, patience 번 연속 나아지지 않으면 멈춘다.
    반환: (곡선, 좁은 점 수, 반복 기록 [(회차, 점수)])
    """
    def score(Q):          # 실제 곡선에서 잰 '휨 에너지 + λ·길이' (최적화 목표와 같은 것)
        return bending_energy(Q, ds) + lam * arc_length(Q)[-1]

    P = C.copy()
    fence = make_fence(C, max_dev) if max_dev > 0 else None
    best = (score(P), P, 0)
    history = [(0, best[0])]
    stall = 0
    for it in range(1, iters + 1):
        N = normals(P)
        lb, ub, tight = corridor(tm, P, N, margin, half_width=trust + 0.1, fence=fence, keep_current=True)
        lo = np.where(tight, lb, np.maximum(lb, -trust))
        hi = np.where(tight, ub, np.minimum(ub, trust))
        a = solve_blend(P, N, lo, np.maximum(hi, lo), ds, lam)
        P, _ = resample_loop(P + N * a[:, None], ds)
        e = score(P)
        history.append((it, e))
        if e < best[0] - 1e-3:
            best, stall = (e, P, int(tight.sum())), 0
        else:
            stall += 1
            if stall >= patience:
                break
    return best[1], best[2], history


def max_curv(P):
    return float(np.abs(ndimage.uniform_filter1d(curvature(P), 5, mode='wrap')).max())


def optimize_line(tm, C, margin, ds, objective='short', kmax=1.25, kphys=1.9, lams=(0.5, 1, 2, 3, 4, 6, 8, 16), bisect=3, **kw):
    """objective='mincurv' → λ = 0 한 번.
    objective='short'   → 여러 λ 로 풀어 본 뒤, 최대 곡률(0.5 m 평균)이 상한 이하인 것 중 가장 짧은 곡선을 고른다.
                          LIMO 는 최고속도 1 m/s 고정이라 감속 기준(곡률 ≈2.2) 아래에선 랩타임 = 길이 → 짧을수록 좋다.
      상한 = max(kmax, min(1.1·k_low, kphys))
        k_low = 시도한 곡선 중 가장 작은 최대 곡률(이 트랙에서 피할 수 없는 굽음의 추정).
                Σκ² 최소(λ=0)가 최대 곡률까지 최소인 것은 아니라서 λ=0 값이 아니라 전체 중 최솟값을 쓴다.
        트랙이 원래 kmax 보다 굽어 있으면 그 굽음의 10 % 까지만 더 허용하되, 차가 낼 수 있는 곡률 kphys
        (LIMO Pro 최소 회전반경 약 0.52 m → 1.9)는 넘지 않는다. k_low 부터 kphys 를 넘으면 k_low 를 상한으로 쓴다(경고).
      고른 λ 와 다음 λ 사이는 bisect 번 이분 탐색해 경계를 좁힌다.
    반환: (곡선, 좁은 점 수, 기록 [(λ, 길이, 최대 곡률)], 적용 상한, k_low)
    """
    runs = {}

    def run(lam):
        R, t, _ = refine(tm, C, margin, ds, lam, **kw)
        runs[lam] = (R, t, arc_length(R)[-1], max_curv(R))
        return runs[lam]

    run(0.0)
    if objective != 'short':
        R, t, L, k = runs[0.0]
        return R, t, [(0.0, L, k)], max(kmax, k), k
    for lam in lams:
        run(lam)
    k_low = min(v[3] for v in runs.values())
    cap = max(kmax, min(1.1 * k_low, kphys)) if k_low <= kphys else k_low
    order = sorted(runs)
    ok = [l for l in order if runs[l][3] <= cap]
    lo = min(ok, key=lambda l: runs[l][2])
    nxt = [l for l in order if l > lo]
    if nxt and runs[nxt[0]][3] > cap:
        hi = nxt[0]
        for _ in range(bisect):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if run(mid)[3] <= cap else (lo, mid)
    ok = [l for l in runs if runs[l][3] <= cap]
    pick = min(ok, key=lambda l: runs[l][2])
    log = [(l, runs[l][2], runs[l][3]) for l in sorted(runs)]
    return runs[pick][0], runs[pick][1], log, cap, k_low


# ───────────────────────── 6. 검사·저장 ─────────────────────────
def curvature(P):
    """세 점 외접원 곡률(부호 있음, 왼쪽 회전 +)."""
    a = np.roll(P, 1, 0)
    c = np.roll(P, -1, 0)
    ab, bc, ca = P - a, c - P, a - c
    cross = ab[:, 0] * bc[:, 1] - ab[:, 1] * bc[:, 0]
    la, lb_, lc = (np.hypot(v[:, 0], v[:, 1]) for v in (ab, bc, ca))
    return 2.0 * cross / np.maximum(la * lb_ * lc, 1e-12)


def align_to_start(R, x0, y0, yaw0):
    """0번 점 = 출발점에 가장 가까운 점, 순서 = 출발 자세의 진행 방향."""
    i0 = int(np.argmin(np.hypot(R[:, 0] - x0, R[:, 1] - y0)))
    R = np.roll(R, -i0, 0)
    head = R[1] - R[0]
    if head[0] * math.cos(yaw0) + head[1] * math.sin(yaw0) < 0:
        R = np.vstack([R[:1], R[1:][::-1]])
    return R


def draw_overlay(tm, ref, R, start, png, scale=3):
    img = Image.fromarray(np.stack([tm.gray] * 3, -1)).resize((tm.cols * scale, tm.rows * scale), Image.NEAREST)
    dr = ImageDraw.Draw(img)

    def px(P):
        row, col = tm.to_cell(P)
        return [(float(c) * scale + scale / 2, float(r) * scale + scale / 2) for r, c in zip(row, col)]
    for P, color, w in ((ref, (40, 90, 255), 1), (R, (230, 30, 30), 2)):
        dr.line(px(np.vstack([P, P[:1]])), fill=color, width=w)
    x, y, yaw = start
    a, b = px(np.array([[x, y], [x + 0.6 * math.cos(yaw), y + 0.6 * math.sin(yaw)]]))
    dr.line([a, b], fill=(0, 170, 0), width=4)
    dr.ellipse([a[0] - 6, a[1] - 6, a[0] + 6, a[1] + 6], outline=(0, 170, 0), width=3)
    img.save(png)


def read_traj(path):
    T = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    return T[:, :3] if T.shape[1] >= 3 else np.hstack([T[:, :2], np.zeros((len(T), 1))])


def make(yml, x0=None, y0=None, yaw0=None, margin=0.30, kmax=1.25, out=None, traj=None,
         ds=0.1, objective='short', iters=12, max_dev=0.8, kphys=1.9, out_ds=0.05, verbose=True):
    """지도 + 궤적 → 레이스라인 (N×2). 출발 자세를 안 주면 궤적 마지막 줄."""
    t0 = time.time()
    if traj is None:
        traj = os.path.splitext(yml)[0] + '_traj.csv'
    if not os.path.exists(traj):
        raise RuntimeError(f'매핑 궤적 없음: {traj} (이 방식은 궤적이 필요하다)')
    T = read_traj(traj)
    if x0 is None:
        x0, y0, yaw0 = (float(v) for v in T[-1])
    say = (lambda f, *a: f(*a)) if verbose else (lambda *_: None)

    say(ui.banner, 'TRACKLINE · 궤적 기반 최소곡률')
    say(ui.step, 1, 5, f'지도  {os.path.basename(yml)}  /  궤적 {len(T)}점  /  출발 ({x0:.2f}, {y0:.2f}, {math.degrees(yaw0):.0f}°)')
    tm = clearance_field(TrackMap(yml), T[:, :2])

    say(ui.step, 2, 5, '궤적 → 닫힌 기준선')
    ref = reference_from_traj(T[:, :2], ds)
    say(ui.info, f'기준선 둘레 {arc_length(ref)[-1]:.2f} m · {len(ref)}점 · 기준선 최소 벽거리 {tm.clearance(ref).min():.2f} m')

    say(ui.step, 3, 5, f'통로 가운데로 정렬 (벽 여유 {margin:.2f} m)')
    C = center_line(tm, ref, margin, ds)
    say(ui.info, f'중앙선 둘레 {arc_length(C)[-1]:.2f} m · 최소 벽거리 {tm.clearance(C).min():.2f} m')

    say(ui.step, 4, 5, '최적화: ' + ('곡률 상한 아래 최단' if objective == 'short' else '최소곡률'))
    R, n_tight, log, cap, k_low = optimize_line(tm, C, margin, ds, objective, kmax, kphys, iters=iters, max_dev=max_dev)
    if k_low > kphys:
        say(ui.warn, f'가장 완만한 곡선도 곡률 {k_low:.2f} > 차량 한계 {kphys} → 주행 때 감속·이탈 주의(지도·여유 확인)')
    elif objective == 'short' and cap > kmax:
        say(ui.warn, f'가장 완만한 곡선도 곡률 {k_low:.2f} > 상한 {kmax} → 이 트랙의 상한을 {cap:.2f} 로 올림')
    for lam, L, k in log:
        say(ui.info, f'λ {lam:6.2f} → 길이 {L:6.2f} m · 최대 곡률 {k:.2f}' + ('' if k <= cap else ui.c('  상한 초과', 'yellow')))
    if n_tight:
        say(ui.warn, f'통로 폭 < 2×여유 인 점 {n_tight}개 → 그 구간은 가운데로 고정')

    say(ui.step, 5, 5, '검사·저장')
    R, length = resample_loop(R, out_ds)
    R = align_to_start(R, x0, y0, yaw0)
    k = np.abs(ndimage.uniform_filter1d(curvature(R), max(3, int(round(0.5 / out_ds))), mode='wrap'))   # 0.5 m 평균 곡률
    clr = tm.clearance(R)
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        np.savetxt(out, R, delimiter=',', fmt='%.4f', header='x,y', comments='')
        draw_overlay(tm, ref, R, (x0, y0, yaw0), os.path.splitext(out)[0] + '.png')

    if verbose:
        k_txt = f'{k.max():.2f} /m, 0.5 m 평균 (상한 {cap:.2f})'
        c_txt = f'{clr.min():.2f} m (여유 {margin})'
        if k.max() > cap + 0.05:
            k_txt = ui.c(k_txt + '  초과', 'yellow')
        if clr.min() < margin - 0.03:
            c_txt = ui.c(c_txt + f'  미달 {int((clr < margin - 0.03).sum())}점', 'yellow')
        rows = [('방식', '매핑 궤적 → 중앙선 → ' + ('곡률 상한 아래 최단' if objective == 'short' else '최소곡률')), ('길이', f'{length:.2f} m'), ('최대 곡률', k_txt),
                ('최소 벽거리', c_txt), ('점 수', f'{len(R)}개 ({out_ds} m 간격)'), ('소요 시간', f'{time.time() - t0:.1f} s')]
        if out:
            rows.append(('저장', f'{out}  (+ .png)'))
        ui.result_box('TRACKLINE RESULT', True, '레이스라인 생성 완료', rows)
    return R, dict(length=length, kmax=float(k.max()), clear_min=float(clr.min()), tight=n_tight)


HINTS = ('매핑을 출발점 근처(진행 방향 같게)에서 끝냈는지 확인: 궤적 끝-출발 거리 2.5 m 이내여야 한다',
         'NAME_traj.csv 가 지도와 같은 매핑에서 나온 것인지 확인',
         '통로가 너무 좁다고 나오면 --margin 을 확인(트랙 최소 폭 1 m → 0.30 이면 차 중심 이동 폭 0.4 m)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('map', help='지도 yaml')
    ap.add_argument('out', nargs='?', default=None, help='기본: MAP_raceline.csv')
    ap.add_argument('--traj', default=None, help='기본: MAP_traj.csv')
    ap.add_argument('--start', nargs=3, type=float, default=None, metavar=('X', 'Y', 'YAW'),
                    help='출발 자세 (기본: 궤적 마지막 줄)')
    ap.add_argument('--margin', type=float, default=0.30, help='벽 여유 [m]')
    ap.add_argument('--kmax', type=float, default=1.25, help='곡률 상한 [1/m] (short: 제약, mincurv: 검사·표시용)')
    ap.add_argument('--kphys', type=float, default=1.9, help='차가 낼 수 있는 최대 곡률 [1/m] (Pro 최소 회전반경 약 0.52 m)')
    ap.add_argument('--objective', choices=['short', 'mincurv'], default='short',
                    help='short = 곡률 상한(--kmax) 아래 최단(기본), mincurv = 최소곡률')
    ap.add_argument('--iters', type=int, default=12, help='최적화 최대 반복 횟수')
    ap.add_argument('--max-dev', type=float, default=0.8, help='중앙선에서 벗어날 수 있는 최대 거리 [m] (0 = 제한 없음)')
    ap.add_argument('--ds', type=float, default=0.1, help='최적화 점 간격 [m]')
    a = ap.parse_args()
    out = a.out or os.path.splitext(a.map)[0] + '_raceline.csv'
    st = a.start or (None, None, None)
    try:
        make(a.map, *st, margin=a.margin, kmax=a.kmax, out=out, traj=a.traj, ds=a.ds, objective=a.objective, iters=a.iters, max_dev=a.max_dev, kphys=a.kphys)
    except Exception as e:
        ui.result_box('TRACKLINE RESULT', False, f'{type(e).__name__}: {e}', [('지도', a.map)], HINTS)
        sys.exit(1)


if __name__ == '__main__':
    main()
