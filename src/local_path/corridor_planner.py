"""통로 기반 local planner + 장애물 인식 (ROS 불필요: numpy + scipy).

원본 race_driver.py의 Frenet lattice(정거장 × 횡후보 격자 DP)를 참고해 새로 설계한 모듈이다.

[장애물 인식: ObstacleGrid]
  차 주변 12 m 창의 5 cm 격자에 log-odds 점수를 둔다.
  - 지도 벽에서 WALL_TOL 넘게 떨어진 스캔점 = 장애물 후보. 그 칸 점수를 올린다.
    이웃 빔이 받쳐 주는 점은 크게(1스캔에 확정), 외톨이 점은 작게 올린다(같은 칸에 2스캔이면 확정).
    그래서 잡음은 걸러지고, 가는 의자 다리처럼 점 1개만 찍히는 물체도 0.2 s 안에 잡힌다.
  - 광선이 지나간 칸은 점수를 내린다(비었다는 증거). 사람이 비키면 다음 스캔들에서 바로 지워진다.
  - 안 보이는 칸은 시간이 지나면 천천히 잊는다(DECAY).
  - 레이스라인에서 LAT_MAX 넘게 떨어진 점은 버린다(열린 방의 사람·가구).
  장애물 점은 칸 안의 실제 측정 좌표(가장 최근 값)를 써서 5 cm 격자의 양자화 오차를 없앤다.

[계획: CorridorPlanner] 한 번 계획(10 Hz)할 때마다:
  1) 통로: 레이스라인을 따라 정거장 DS 간격 K개를 두고, 각 정거장의 횡 직선(±LAT, 2 cm) 위에서
     차체(진행 방향으로 늘어놓은 원 여러 개)가 들어가는 구간 [lo, hi]들을 구한다.
  2) 좌우 선택: 정거장별 구간을 노드로, 옆으로 옮겨 갈 수 있는(DO_MAX) 구간끼리를 간선으로 한 그래프에서
     DP로 하나를 고른다. 비용 = 레이스라인에서 벗어남 + 좁음 + '직전 계획이 지나던 구간에서 벗어남'.
     마지막 항 때문에 장애물을 어느 쪽으로 지날지가 계획마다 뒤집히지 않는다(정한 쪽이 막힐 때만 바뀜).
  3) QP: 고른 구간을 경계로 오프셋 a_k를 한 번에 푼다.
       min  w_dev Σa² + w_kap Σ(κ−κr)² + w_dkap Σ(Δ(κ−κr))² + w_hyst Σ(a − a_prev)² + w_soft Σslack²
       s.t. lo_k ≤ a_k ≤ hi_k (차체가 들어감),  a_k ± slack ≥/≤ 선호 구간(벽 0.30·장애물 0.45 여유, 여유 있으면),
            |κ_k| ≤ κ_max,  κ_k ≈ κr + κr²·a_k + a″_k  (raceline_optimizer와 같은 Frenet 선형화)
            a_0 = 현재 횡편차, a_1 − a_0 ≈ ds·tan(방향 오차)
     솔버는 작은 ADMM(OSQP 방식)이다(아래 qp_admm). 변수 수십 개라 수 ms 걸린다.
  4) 속도: v ≤ min(vmax, √(A_LAT/|κ|)), 가감속 한계로 앞뒤 훑기. 막혔으면 막힌 곳 STOP_MARGIN 앞에서 0.

결정론적이다(난수 없음).
"""
import math

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import label
from scipy.spatial import cKDTree

# ---------------- 장애물 인식 ----------------
OG_RES = 0.05
OG_HALF = 6.0
WALL_TOL = 0.20          # 지도 벽에서 이보다 먼 점 = 장애물 후보 (원본 0.22)
LAT_MAX = 1.8            # 레이스라인에서 이보다 먼 점은 무시
RANGE_MAX = 5.5
L_HIT, L_HIT1, L_MISS = 1.0, 0.5, 0.4   # 받쳐진 점 / 외톨이 점 / 광선 통과
L_OCC = 0.75             # 이 점수 넘으면 장애물
L_MIN, L_MAXV = -1.0, 3.0
DECAY = 4.0              # 관측 없는 칸의 양수 점수 시정수(s)
MISS_SHORT = 0.10        # 끝점 앞 이만큼은 지우지 않음(물체 가장자리 보호)


class ObstacleGrid:
    def __init__(self, map_clear, near_line=None):
        """map_clear(P) → 지도 벽까지 거리, near_line(P) → bool(레이스라인 근처) 또는 None."""
        self.map_clear = map_clear
        self.near_line = near_line
        self.n = int(2 * OG_HALF / OG_RES)
        self.L = np.zeros((self.n, self.n), np.float32)
        self.px = np.zeros((self.n, self.n), np.float32)        # 칸 안 실제 측정 좌표
        self.py = np.zeros((self.n, self.n), np.float32)
        self.org = None
        self.t = None

    def _recenter(self, x, y):
        nx0 = math.floor((x - OG_HALF) / OG_RES) * OG_RES
        ny0 = math.floor((y - OG_HALF) / OG_RES) * OG_RES
        if self.org is None:
            self.org = (nx0, ny0)
            return
        if abs(nx0 - self.org[0]) < 1.0 and abs(ny0 - self.org[1]) < 1.0:
            return
        sx = int(round((nx0 - self.org[0]) / OG_RES))
        sy = int(round((ny0 - self.org[1]) / OG_RES))
        for A in (self.L, self.px, self.py):
            B = np.zeros_like(A)
            n = self.n
            xs, xd = (slice(sx, n), slice(0, n - sx)) if sx >= 0 else (slice(0, n + sx), slice(-sx, n))
            ys, yd = (slice(sy, n), slice(0, n - sy)) if sy >= 0 else (slice(0, n + sy), slice(-sy, n))
            if abs(sx) < n and abs(sy) < n:
                B[yd, xd] = A[ys, xs]
            A[...] = B
        self.org = (self.org[0] + sx * OG_RES, self.org[1] + sy * OG_RES)

    def _idx(self, X, Y):
        return ((Y - self.org[1]) / OG_RES).astype(np.int64), ((X - self.org[0]) / OG_RES).astype(np.int64)

    def update(self, t, sensor, ang, rng, dang):
        """t: 시각(s), sensor: 라이다 (x, y, yaw) map 기준, ang/rng: 각 빔 (rng = inf면 반사 없음),
        dang: 빔 간격(rad). 반환: 이번 스캔의 장애물 후보 점 수."""
        lx, ly, lyaw = sensor
        self._recenter(lx, ly)
        if self.t is not None and t > self.t:
            pos = self.L > 0
            self.L[pos] *= math.exp(-(t - self.t) / DECAY)
        self.t = t
        valid = np.isfinite(rng)
        r_end = np.where(valid, np.minimum(rng, RANGE_MAX), RANGE_MAX)
        a = ang + lyaw
        c, s = np.cos(a), np.sin(a)
        # --- 광선 통과(빈칸) ---
        steps = np.arange(0.15, RANGE_MAX, OG_RES * 0.9)
        m = steps[None, :] < (r_end - MISS_SHORT)[:, None]
        X = lx + c[:, None] * steps[None, :]
        Y = ly + s[:, None] * steps[None, :]
        iy, ix = self._idx(X[m], Y[m])
        ok = (iy >= 0) & (iy < self.n) & (ix >= 0) & (ix < self.n)
        miss = np.unique(iy[ok] * self.n + ix[ok])
        # --- 끝점(장애물 후보) ---
        hit = valid & (rng < RANGE_MAX)
        HX, HY = lx + c * rng, ly + s * rng
        P = np.stack([HX, HY], 1)
        cand = np.zeros(len(rng), bool)
        if hit.any():
            cand[hit] = self.map_clear(P[hit]) > WALL_TOL
            if self.near_line is not None and cand.any():
                cand[cand] = self.near_line(P[cand])
        # 받쳐짐: 이웃 빔 끝점이 가까움 (간격 기준은 거리에 비례: 먼 곳은 빔 사이가 넓다)
        gap = np.maximum(0.06, 3.0 * np.where(hit, rng, 0) * dang)
        d_next = np.full(len(rng), np.inf)
        d_next[:-1] = np.hypot(np.diff(HX), np.diff(HY))
        d_prev = np.roll(d_next, 1)
        d_prev[0] = np.inf
        sup = ((d_next < gap) & np.roll(cand, -1)) | ((d_prev < gap) & np.roll(cand, 1))
        sup &= cand
        iy, ix = self._idx(HX[cand], HY[cand])
        ok = (iy >= 0) & (iy < self.n) & (ix >= 0) & (ix < self.n)
        hid = iy[ok] * self.n + ix[ok]
        inc = np.where(sup[cand][ok], L_HIT, L_HIT1)
        Lf = self.L.reshape(-1)
        miss = np.setdiff1d(miss, hid)
        Lf[miss] = np.maximum(L_MIN, Lf[miss] - L_MISS)
        # 같은 칸에 여러 점 → 가장 큰 증가 한 번
        order = np.argsort(-inc)
        hu, first = np.unique(hid[order], return_index=True)
        Lf[hu] = np.minimum(L_MAXV, np.maximum(Lf[hu], 0) + inc[order][first])
        self.px.reshape(-1)[hid] = HX[cand][ok]
        self.py.reshape(-1)[hid] = HY[cand][ok]
        return int(cand.sum())

    def points(self):
        """확정 장애물 점들 (M×2)."""
        if self.org is None:
            return np.zeros((0, 2))
        k = self.L > L_OCC
        return np.stack([self.px[k], self.py[k]], 1).astype(float)

    def clusters(self):
        """확정 장애물 덩어리 수."""
        if self.org is None:
            return 0
        return int(label(self.L > L_OCC, structure=np.ones((3, 3)))[1])


# ---------------- QP 솔버 (ADMM, OSQP 방식) ----------------
def _ruiz(P, A, iters=15):
    """Ruiz 평형화: 변수·제약 행의 크기를 1 근처로 맞춘다(곡률 행 1/ds² = 16 과 경계 행 1 의 차이 해소)."""
    n, m = P.shape[0], A.shape[0]
    D, E = np.ones(n), np.ones(m)
    Ps, As = P.copy(), A.copy()
    for _ in range(iters):
        cn = np.maximum(np.abs(Ps).max(0), np.abs(As).max(0))
        rn = np.abs(As).max(1)
        d = 1 / np.sqrt(np.where(cn > 1e-9, cn, 1))
        e = 1 / np.sqrt(np.where(rn > 1e-9, rn, 1))
        Ps = d[:, None] * Ps * d[None, :]
        As = e[:, None] * As * d[None, :]
        D *= d
        E *= e
    return Ps, As, D, E


def qp_admm(P, q, A, l, u, x0=None, rho=0.1, sigma=1e-6, alpha=1.6, iters=2000, eps=1e-4):
    """min ½xᵀPx + qᵀx  s.t. l ≤ Ax ≤ u.  반환 (x, 수렴 여부, 제약 위반 최대값).
    OSQP 알고리즘의 축약판: Ruiz 스케일링 → ADMM 반복 → 잔차 비율로 ρ 조정(필요할 때만 다시 분해).
    (P + σI + Aᵀ diag(ρ) A)는 ρ가 바뀔 때만 촐레스키 분해한다. 등식 행은 ρ를 1000배로 둔다."""
    Ps, As, D, E = _ruiz(P, A)
    c = 1.0 / max(1.0, np.abs(Ps).max())
    Ps, qs = Ps * c, (D * q) * c
    ls, us = E * l, E * u
    n, m = Ps.shape[0], As.shape[0]
    eq = np.abs(us - ls) < 1e-9

    def factor(rh):
        r = np.where(eq, rh * 1e3, rh)
        return r, cho_factor(Ps + sigma * np.eye(n) + As.T @ (r[:, None] * As))

    r, cf = factor(rho)
    x = np.zeros(n) if x0 is None else x0 / D
    z = np.clip(As @ x, ls, us)
    y = np.zeros(m)
    for it in range(iters):
        xt = cho_solve(cf, sigma * x - qs + As.T @ (r * z - y))
        zt = As @ xt
        x = alpha * xt + (1 - alpha) * x
        zr = alpha * zt + (1 - alpha) * z
        zn = np.clip(zr + y / r, ls, us)
        y = y + r * (zr - zn)
        z = zn
        if it % 10 == 9:
            Ax, Px, Aty = As @ x, Ps @ x, As.T @ y
            rp = np.abs(Ax - z).max()
            rd = np.abs(Px + qs + Aty).max()
            sp = max(np.abs(Ax).max(), np.abs(z).max(), 1e-9)
            sd = max(np.abs(Px).max(), np.abs(Aty).max(), np.abs(qs).max(), 1e-9)
            if rp <= eps * (1 + sp) and rd <= eps * (1 + sd):
                break
            if it % 50 == 49:                                          # ρ 조정
                k = math.sqrt((rp / sp) / max(rd / sd, 1e-12))
                if k > 5 or k < 0.2:
                    rho = float(np.clip(rho * k, 1e-6, 1e6))
                    r, cf = factor(rho)
    xo = D * x
    Ax = A @ xo
    viol = float(max(0.0, (l - Ax).max(), (Ax - u).max()))
    return xo, viol < 5e-3, viol


# ---------------- 계획 ----------------
class Params:
    DS = 0.25                # 정거장 간격 (m)
    K = 30                   # 정거장 수 (7.5 m)
    LAT = 1.6                # 횡 범위 ±
    DLAT = 0.02
    DO_MAX = 0.18            # 정거장당 최대 횡변화 (기울기 0.72)
    BODY_OFF = (-0.12, -0.06, 0.0, 0.06, 0.12)   # 차체 원 중심(진행 방향, base_link 기준)
    C_HARD = 0.165           # 원 중심-장애물 최소 거리
    C_PREF_WALL = 0.30       # 선호 여유 (공간이 있으면 지킴)
    C_PREF_OBS = 0.45
    PREF_DQ = 0.1            # 선호 구간: 최대 여유 점수에서 이만큼 모자란 곳까지
    STATIC_BIAS = 0.03       # 격자 지도 거리 → 실제 벽면 거리 보정
    KAP_MAX = 1.9            # 곡률 상한(차량 한계 근처)
    W_DEV, W_KAP, W_DKAP, W_HYST, W_SOFT, W_HEAD = 0.3, 0.6, 0.15, 0.3, 30.0, 0.0
    # W_HEAD(시작 방향을 차 방향에 맞춤)는 0: 커브 진입 때 차 방향이 늦어 계획마다 바깥으로 밀리는 누적이 생겼다(시뮬 확인)
    W_TOPO_HYST = 4.0        # 좌우 선택 hysteresis (구간 밖으로 벗어난 거리²)
    W_TOPO_NARROW = 2.0      # 좁은 구간 벌점
    VMAX, A_LAT, A_ACC, A_DEC = 1.0, 2.2, 2.0, 1.8
    STOP_MARGIN = 0.35
    VERIFY_ITERS = 2         # 촘촘한 검사 위반 시 다시 계획 횟수
    VERIFY_TOL = 0.01
    VERIFY_SKIP = 0.15       # 차 바로 앞은 검사 안 함(m)
    VERIFY_BLOCK = 3         # 위반 위치 막는 횡 칸 수(±, 2 cm 칸)
    C_SLOW = 0.22            # 장애물 여유(원 중심)가 이보다 작으면 감속 (차체 겉면 약 0.10 m)
    V_TIGHT = 0.5            # C_HARD에서의 속도
    SLOW_PAD = 0.5           # 감속 구간 앞뒤 확장(m)


def intervals(free):
    """bool 1차원 → [(i0, i1)] 연속 True 구간(양끝 포함)."""
    f = np.concatenate([[False], free, [False]]).astype(np.int8)
    d = np.diff(f)
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1))


def speed_profile(kap, ds, vlim, v0, a_lat, a_acc, a_dec, v_end=None):
    v = np.minimum(vlim, np.sqrt(a_lat / np.maximum(np.abs(kap), 1e-3)))
    if v_end is not None:
        v[-1] = min(v[-1], v_end)
    for i in range(len(v) - 2, -1, -1):                       # 뒤→앞: 감속 한계
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * a_dec * ds))
    v[0] = min(v[0], max(v0, 0.0) + 0.3)
    for i in range(1, len(v)):                                # 앞→뒤: 가속 한계
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * a_acc * ds))
    return v


class CorridorPlanner:
    def __init__(self, R, wall_clear, prm=None):
        """R: 닫힌 레이스라인 (N×2, 간격 약 0.05 m). wall_clear(P): 지도 벽까지 거리(격자 값)."""
        self.p = prm or Params()
        Q = np.vstack([R, R[:1]])
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(Q, axis=0).T))])
        self.Ltot = s[-1]
        self.cs = CubicSpline(s, Q, bc_type='periodic')
        self.ds = 0.05
        self.s = np.arange(0, self.Ltot, self.ds)
        self.R = self.cs(self.s)
        d1, d2 = self.cs(self.s, 1), self.cs(self.s, 2)
        sp = np.hypot(d1[:, 0], d1[:, 1])
        self.T = d1 / sp[:, None]
        self.N = np.stack([-self.T[:, 1], self.T[:, 0]], 1)
        self.kr = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / sp ** 3
        self.n = len(self.s)
        self.kd = cKDTree(self.R)
        self.wall_clear = wall_clear
        self.obs = np.zeros((0, 2))
        self.okd = None
        self.prev = None          # (s 배열, a 배열) 직전 계획
        self.idx = None
        self.xsol = None
        self.stat = {}

    # ----- 보조 -----
    def near_line(self, P):
        return self.kd.query(P, distance_upper_bound=LAT_MAX)[0] < LAT_MAX

    def set_obstacles(self, P):
        self.obs = P
        self.okd = cKDTree(P) if len(P) else None

    def obs_clear(self, P):
        if self.okd is None:
            return np.full(len(P), 9.0)
        return self.okd.query(P, distance_upper_bound=2.0)[0]

    def project(self, x, y):
        if self.idx is None:
            i = int(self.kd.query([x, y])[1])
        else:
            cand = (self.idx + np.arange(-40, 160)) % self.n
            i = int(cand[np.argmin(np.hypot(self.R[cand, 0] - x, self.R[cand, 1] - y))])
        self.idx = i
        o = (x - self.R[i, 0]) * self.N[i, 0] + (y - self.R[i, 1]) * self.N[i, 1]
        return i, o

    def at(self, sq):
        """호길이 sq(여러 개) → (점, 법선, 접선, 기준 곡률)."""
        f = (np.asarray(sq) % self.Ltot) / self.ds
        i0 = np.floor(f).astype(int) % self.n
        i1 = (i0 + 1) % self.n
        w = (f - np.floor(f))[:, None]
        R = self.R[i0] * (1 - w) + self.R[i1] * w
        T = self.T[i0] * (1 - w) + self.T[i1] * w
        T /= np.hypot(T[:, 0], T[:, 1])[:, None]
        N = np.stack([-T[:, 1], T[:, 0]], 1)
        kr = self.kr[i0] * (1 - w[:, 0]) + self.kr[i1] * w[:, 0]
        return R, N, T, kr

    # ----- 1) 통로 -----
    def corridor(self, Rk, Nk, Tk):
        p = self.p
        d = np.arange(-p.LAT, p.LAT + 1e-9, p.DLAT)
        K, J = len(Rk), len(d)
        C = Rk[:, None, :] + Nk[:, None, :] * d[None, :, None]           # (K, J, 2)
        cw = np.full((K, J), 9.0)
        co = np.full((K, J), 9.0)
        for e in p.BODY_OFF:
            Q = (C + e * Tk[:, None, :]).reshape(-1, 2)
            cw = np.minimum(cw, (self.wall_clear(Q) - p.STATIC_BIAS).reshape(K, J))
            co = np.minimum(co, self.obs_clear(Q).reshape(K, J))
        return d, cw, co

    # ----- 2) 좌우 선택 -----
    def choose(self, d, free, prev_a):
        p = self.p
        K = free.shape[0]
        nodes = [[(d[a], d[b]) for a, b in intervals(free[k])] for k in range(K)]
        INF = 1e18
        cost = []
        back = []
        last = -1
        for k in range(K):
            ck = []
            bk = []
            for (lo, hi) in nodes[k]:
                tgt = min(max(0.0, lo), hi)                                   # 레이스라인에 가장 가까운 점
                c = p.W_DEV * tgt ** 2 + p.W_TOPO_NARROW * max(0.0, 0.30 - (hi - lo)) ** 2 / 0.09
                if prev_a is not None and np.isfinite(prev_a[k]):
                    out = max(0.0, lo - prev_a[k], prev_a[k] - hi)
                    c += p.W_TOPO_HYST * out ** 2
                if k == 0:
                    ck.append(c)
                    bk.append(-1)
                    continue
                best, bi = INF, -1
                for i, (plo, phi) in enumerate(nodes[k - 1]):
                    if cost[k - 1][i] >= INF:
                        continue
                    if lo > phi + p.DO_MAX or hi < plo - p.DO_MAX:
                        continue
                    ptgt = min(max(0.0, plo), phi)
                    v = cost[k - 1][i] + 0.5 * (tgt - ptgt) ** 2
                    if v < best:
                        best, bi = v, i
                ck.append(best + c if bi >= 0 else INF)
                bk.append(bi)
            cost.append(ck)
            back.append(bk)
            if any(v < INF for v in ck):
                last = k
            else:
                break
        if last < 0:
            return -1, None
        j = int(np.argmin(cost[last]))
        seq = [j]
        for k in range(last, 0, -1):
            j = back[k][j]
            seq.append(j)
        seq = seq[::-1]
        return last, [nodes[k][seq[k]] for k in range(last + 1)]

    # ----- 3) QP -----
    def solve(self, lo, hi, plo, phi, kr, a0, slope0, prev_a):
        p = self.p
        K = len(lo)
        ds = p.DS
        n = 2 * K                                                            # a (K) + slack (K)
        # 곡률 행: κ_k = kr_k + kr_k² a_k + (a_{k+1} − 2a_k + a_{k−1})/ds², k = 1..K−2
        rows = []
        for k in range(1, K - 1):
            r = np.zeros(n)
            r[k - 1] += 1 / ds ** 2
            r[k] += -2 / ds ** 2 + kr[k] ** 2
            r[k + 1] += 1 / ds ** 2
            rows.append(r)
        Kc = np.array(rows) if rows else np.zeros((0, n))
        kc0 = kr[1:K - 1]
        Ia = np.zeros((K, n))
        Ia[:, :K] = np.eye(K)
        Is = np.zeros((K, n))
        Is[:, K:] = np.eye(K)
        Hq = np.zeros((n, n))
        g = np.zeros(n)
        # 레이스라인에 가깝게
        Hq[:K, :K] += 2 * p.W_DEV * ds * np.eye(K)
        # 레이스라인 대비 곡률 차이² (κ − κr)², 그 변화²: 비켜 갈 때만 생기는 비용 → 장애물 없으면 레이스라인 그대로.
        # (κ² 자체를 줄이면 국소 '최소곡률 선'이 되어 레이스라인보다 길어진다 — 1 m/s 상한에선 손해)
        Hq += 2 * p.W_KAP * ds * Kc.T @ Kc
        if len(Kc) > 1:
            Dk = Kc[1:] - Kc[:-1]
            Hq += 2 * p.W_DKAP / ds * Dk.T @ Dk
        # 직전 계획과 비슷하게
        if prev_a is not None:
            m = np.isfinite(prev_a[:K])
            w = np.zeros(K)
            w[m] = 2 * p.W_HYST * ds
            Hq[:K, :K] += np.diag(w)
            g[:K] -= w * np.where(m, prev_a[:K], 0)
        # 시작 방향
        hrow = np.zeros(n)
        hrow[0], hrow[1] = -1 / ds, 1 / ds
        Hq += 2 * p.W_HEAD * np.outer(hrow, hrow)
        g -= 2 * p.W_HEAD * slope0 * hrow
        # 선호 여유 slack
        Hq[K:, K:] += 2 * p.W_SOFT * np.eye(K)
        # 제약
        A = [Ia, Ia + Is, Ia - Is, Is, Kc]
        lo = lo.copy()
        hi = hi.copy()
        lo[0] = hi[0] = a0
        L = [lo, plo, np.full(K, -9.0), np.zeros(K), -p.KAP_MAX - kc0]
        U = [hi, np.full(K, 9.0), phi, np.full(K, 9.0), p.KAP_MAX - kc0]
        A = np.vstack(A)
        L = np.concatenate(L)
        U = np.concatenate(U)
        x0 = None
        if self.xsol is not None and len(self.xsol) == n:
            x0 = self.xsol
        x, ok, viol = qp_admm(Hq, g, A, L, U, x0=x0)
        if not ok:          # 곡률 상한을 못 지키는 통로(급히 비켜야 함) → 곡률은 비용으로만 두고 다시
            keep = np.ones(len(L), bool)
            keep[-len(kc0):] = False
            x, ok, viol = qp_admm(Hq, g, A[keep], L[keep], U[keep], x0=x0)
            self.stat['kap_relaxed'] = True
        self.stat['qp_viol'] = viol
        self.xsol = x
        return x[:K]

    def verify(self, P, sq):
        """경로 P(0.05 m)를 경로 방향 차체 원으로 검사 → 처음 C_HARD − VERIFY_TOL 미만인 점 번호(없으면 None).
        차 바로 앞(VERIFY_SKIP)은 건너뛴다(이미 붙어 있는 상태에서 빠져나오는 계획 허용)."""
        p = self.p
        if len(P) < 3:
            return None
        H = np.arctan2(np.gradient(P[:, 1]), np.gradient(P[:, 0]))
        T = np.stack([np.cos(H), np.sin(H)], 1)
        c = np.full(len(P), 9.0)
        for e in p.BODY_OFF:
            Q = P + e * T
            c = np.minimum(c, np.minimum(self.wall_clear(Q) - p.STATIC_BIAS, self.obs_clear(Q)))
        bad = np.nonzero((c < p.C_HARD - p.VERIFY_TOL) & (sq > p.VERIFY_SKIP))[0]
        return int(bad[0]) if len(bad) else None

    # ----- 전체 -----
    def plan(self, x, y, yaw, v_meas, vmax=None):
        """반환 dict(P=경로 M×2, v=속도 M, blocked, kk(도달 정거장), cmin, ...) 또는 None(첫 정거장도 불가)."""
        p = self.p
        vmax = p.VMAX if vmax is None else vmax
        self.stat = {}
        i0, o0 = self.project(x, y)
        s0 = self.s[i0]
        sk = s0 + p.DS * np.arange(p.K + 1)                               # 0 = 차 위치
        Rk, Nk, Tk, kr = self.at(sk)
        d, cw, co = self.corridor(Rk, Nk, Tk)
        free = np.minimum(cw, co) >= p.C_HARD
        # 차 위치(정거장 0)는 현재 횡편차를 포함하도록 열어 둔다(이미 붙어 있어도 빠져나오게)
        j0 = int(np.clip(round((o0 + p.LAT) / p.DLAT), 0, len(d) - 1))
        free[0, :] = False
        free[0, max(0, j0 - 2):j0 + 3] = True
        # 직전 계획 오프셋을 이번 정거장에 옮김
        prev_a = None
        if self.prev is not None:
            ps, pa = self.prev
            rel = (sk - ps[0]) % self.Ltot
            prel = (ps - ps[0]) % self.Ltot
            prev_a = np.interp(rel, prel, pa, left=np.nan, right=np.nan)
        # 계획 → 촘촘한 검사(0.05 m, 경로 방향 차체) → 위반 칸을 막고 다시. 정거장(0.25 m)·레이스라인 방향 검사만으로는
        # 정거장 사이에서 경로가 휠 때 가는 물체(의자 다리)가 빠져나간다(시뮬: 계획 경로 자체가 겉면 −0.6 cm).
        for it in range(p.VERIFY_ITERS + 1):
            last, chosen = self.choose(d, free, prev_a)
            if last < 1:
                self.prev = None
                self.stat.update(blocked=True, kk=last, o0=o0)
                return None
            K = last + 1
            lo = np.array([c[0] for c in chosen])
            hi = np.array([c[1] for c in chosen])
            # 선호 구간(단계식): 여유 점수 q = min(장애물/C_PREF_OBS, 벽/C_PREF_WALL). 선택한 구간 안의 최대 q에서
            # PREF_DQ만큼 모자란 곳까지(최대 1 = 선호 여유 충족). 선호 여유가 아예 안 되는 좁은 틈에서도 '가능한 만큼'
            # 떨어지게 한다(예전: 0.45 m가 안 되면 선호 구간이 비어 하한 C_HARD에 붙음 → 차체 겉면 여유 5 cm).
            q = np.minimum(co[:K] / p.C_PREF_OBS, cw[:K] / p.C_PREF_WALL)
            plo, phi = lo.copy(), hi.copy()
            for k in range(1, K):
                mi = (d >= lo[k]) & (d <= hi[k])
                if not mi.any():
                    continue
                qk = np.where(mi, q[k], -1.0)
                jm = int(np.argmax(qk))
                m = qk >= min(1.0, qk[jm] - p.PREF_DQ)
                for a_, b_ in intervals(m):                       # 최대점이 든 연속 구간만
                    if a_ <= jm <= b_:
                        plo[k], phi[k] = d[a_], d[b_]
                        break
            th_ref = math.atan2(Tk[0, 1], Tk[0, 0])
            he = math.atan2(math.sin(yaw - th_ref), math.cos(yaw - th_ref))
            slope0 = math.tan(max(-1.2, min(1.2, he))) * (1 - kr[0] * o0)
            a = self.solve(lo, hi, plo, phi, kr[:K], o0, slope0, prev_a)
            a = np.clip(a, lo, hi)
            # 경로 점 (0.05 m)
            sq = np.arange(0, (K - 1) * p.DS + 1e-9, 0.05)
            aq = CubicSpline(np.arange(K) * p.DS, a, bc_type='natural')(sq) if K >= 3 else np.interp(sq, np.arange(K) * p.DS, a)
            Rq, Nq, _, _ = self.at(s0 + sq)
            P = Rq + Nq * aq[:, None]
            ib = self.verify(P, sq) if p.VERIFY_ITERS > 0 else None
            if ib is None or it == p.VERIFY_ITERS:
                break
            k = int(round(sq[ib] / p.DS))
            j = int(round((aq[ib] + p.LAT) / p.DLAT))
            free[max(1, k - 1):k + 2, max(0, j - p.VERIFY_BLOCK):j + p.VERIFY_BLOCK + 1] = False
            self.xsol = None
            self.stat['verify_replan'] = it + 1
        trunc = False
        if ib is not None and p.VERIFY_ITERS > 0:                                 # 그래도 위반: 그 앞에서 멈추게 자름(막힘 처리)
            n = max(2, ib)
            P, sq, aq = P[:n], sq[:n], aq[:n]
            trunc = True
            self.stat['verify_fail'] = True
        kap = curvature(P)
        blocked = last < p.K or trunc
        vlim = np.full(len(P), vmax)
        # 장애물 옆을 빠듯하게 지나는 구간만 감속: 정거장 여유(원 중심 기준)가 C_SLOW 미만이고 장애물이 원인일 때
        # C_HARD에서 V_TIGHT, C_SLOW에서 vmax로 선형. 앞뒤 SLOW_PAD 만큼 넓혀 진입 전에 줄인다.
        ja = np.clip(np.round((a + p.LAT) / p.DLAT).astype(int), 0, len(d) - 1)
        cst_w, cst_o = cw[np.arange(K), ja], co[np.arange(K), ja]
        if p.V_TIGHT < vmax:
            tight = (cst_o < p.C_SLOW) & (cst_o <= cst_w + 0.05)
            vst = np.where(tight, np.interp(np.minimum(cst_w, cst_o), [p.C_HARD, p.C_SLOW], [p.V_TIGHT, vmax]), vmax)
            vst[0] = vmax
            sk_ = np.arange(K) * p.DS
            for k in np.nonzero(vst < vmax)[0]:
                vlim[np.abs(sq - sk_[k]) <= p.SLOW_PAD] = np.minimum(vlim[np.abs(sq - sk_[k]) <= p.SLOW_PAD], vst[k])
        if blocked:
            vlim[sq > sq[-1] - p.STOP_MARGIN] = 0.0
            vlim = np.minimum(vlim, 0.5)
        v = speed_profile(kap, 0.05, vlim, abs(v_meas), p.A_LAT, p.A_ACC, p.A_DEC, 0.0 if blocked else None)
        cmin = float(np.minimum(cst_w, cst_o)[1:].min()) if K > 1 else 0.0
        self.prev = (sk[:K], a)
        self.stat.update(blocked=blocked, kk=last, o0=o0, cmin=cmin, nobs=len(self.obs))
        return dict(P=P, v=v, blocked=blocked, kk=last, a=a, sk=sk[:K], lo=lo, hi=hi)


def curvature(P):
    """열린 경로의 점별 곡률 (세 점 외접원)."""
    if len(P) < 3:
        return np.zeros(len(P))
    a = P[1:-1] - P[:-2]
    b = P[2:] - P[1:-1]
    c = P[2:] - P[:-2]
    cr = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    den = np.hypot(*a.T) * np.hypot(*b.T) * np.hypot(*c.T)
    k = np.where(den > 1e-12, 2 * cr / np.maximum(den, 1e-12), 0)
    return np.concatenate([[k[0]], k, [k[-1]]])
