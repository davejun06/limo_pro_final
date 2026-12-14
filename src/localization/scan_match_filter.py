"""스캔매칭 + 칼만 위치추정 계산에 사용 (localizer_node.py 가 호출)"""
import math

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

# ---- 기본 파라미터 ----
D_CAP = 0.6             # 거리장 상한 (m)
SIGMA = 0.05            # 빔 끝-벽 거리 잡음 (m): 라이다 1.5 cm + 지도 오차 + 덕트 주름
CORR = 1.0              # 빔 상관 보정 c (정보량 할인). 오프라인 시뮬 비교에서 0.1~2 중 1.0 선택
HUBER = 0.05            # 이 거리 넘으면 가중치 δ/|r|
TAU = (0.06, 2.0, 0.10, 0.30)   # 이상점 문턱 τ = clip(a + b·퍼짐, lo, hi)
N_BEAMS = 120
GN_ITERS = 6
A_TRANS, A_ROT = 0.03, 0.03                  # 움직임 잡음 비율
Q_FLOOR = (0.004, 0.004, math.radians(0.3))  # 매 갱신 최소 잡음 (m, m, rad)
K_SIG0, K_RW, K_LIM = 0.05, 0.003, 0.15      # odom 배율 k: 초기 σ, 1 m당 변화 σ, 허용 범위 1±
P_MAX_XY = 0.5          # 위치 공분산 상한(σ, m): 오래 정보가 없어도 수치가 폭주하지 않게
HIT = 0.08              # 점수: 벽까지 이 거리 안이면 '맞음'
LOST_SCORE, LOST_N = 0.40, 5     # 점수 < 0.40이 5번 연속 → LOST
DROP, DROP_N = 0.10, 3           # 평소 점수(이동 평균)보다 0.10 낮은 게 3번 연속 → 국소 탐색
SEARCH_GAP = 10                  # 탐색 최소 간격(갱신 횟수)
HYP_N, HYP_MARGIN = 3, 0.05      # 가설이 연속 3번, 평균 0.05 이상 이겨야 교체
POSE_CLR = 0.10                  # 후보 자세: 벽에서 이만큼 떨어져 있어야 함


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def compose(x, u):
    """x ⊕ u : x 자세에서 자기 좌표 u만큼 이동."""
    c, s = math.cos(x[2]), math.sin(x[2])
    return np.array([x[0] + c * u[0] - s * u[1], x[1] + s * u[0] + c * u[1], wrap(x[2] + u[2])])


def relative(a, b):
    """a 기준으로 본 b (a⁻¹ ⊕ b)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2])])


def transform(x, pts):
    c, s = math.cos(x[2]), math.sin(x[2])
    return x[0] + c * pts[:, 0] - s * pts[:, 1], x[1] + s * pts[:, 0] + c * pts[:, 1], c, s


class DistanceField:
    """점유 격자 → 벽까지 거리장 D와 기울기. 양선형 보간(연속 함수라 Gauss-Newton이 잘 수렴한다)."""

    def __init__(self, occ, res, ox, oy, free=None, cap=D_CAP, smooth=1.0):
        """occ, free: bool 배열, 행 0 = y 최소(아래). (ox, oy) = 칸 (0,0)의 모서리 좌표.
        free(통행 가능 칸)가 없으면 '벽이 아닌 곳'을 통행 가능으로 본다."""
        d = np.minimum(distance_transform_edt(~occ) * res, cap)
        if smooth > 0:
            d = gaussian_filter(d, smooth)
        self.D = d.astype(np.float32)
        gy, gx = np.gradient(self.D, res)
        self.gx, self.gy = gx.astype(np.float32), gy.astype(np.float32)
        self.res, self.ox, self.oy, self.cap = res, ox, oy, cap
        self.H, self.W = occ.shape
        self.free = free if free is not None else ~occ

    def _uv(self, X, Y):
        return (Y - self.oy) / self.res - 0.5, (X - self.ox) / self.res - 0.5   # 행, 열 (칸 중심 기준)

    def value(self, X, Y):
        r, c = self._uv(X, Y)
        return map_coordinates(self.D, [r, c], order=1, mode='constant', cval=self.cap)

    def value_grad(self, X, Y):
        r, c = self._uv(X, Y)
        k = dict(order=1, mode='constant')
        return (map_coordinates(self.D, [r, c], cval=self.cap, **k),
                map_coordinates(self.gx, [r, c], cval=0.0, **k),
                map_coordinates(self.gy, [r, c], cval=0.0, **k))

    def pose_ok(self, x):
        """차가 있을 수 있는 자리인가: 통행 가능 칸 + 벽에서 POSE_CLR 이상."""
        i, j = int((x[1] - self.oy) / self.res), int((x[0] - self.ox) / self.res)
        if not (0 <= i < self.H and 0 <= j < self.W) or not self.free[i, j]:
            return False
        return float(self.value(np.array([x[0]]), np.array([x[1]]))[0]) >= POSE_CLR


class CorrelativeSearch:
    """자세 격자 전수 탐색. 미리 '벽 근접도' 표 L = exp(−D²/2s²)를 거친 해상도로 만들어 둔다."""

    def __init__(self, df, step=0.05, s=0.10):
        k = max(1, int(round(step / df.res)))
        H, W = (df.H // k) * k, (df.W // k) * k
        D = df.D[:H, :W].reshape(H // k, k, W // k, k).min(axis=(1, 3))     # 칸 안 최소거리(벽을 놓치지 않게)
        self.L = np.pad(np.exp(-0.5 * (D / s) ** 2).astype(np.float32), 1)  # 밖 = 0
        self.step, self.ox, self.oy = df.res * k, df.ox - df.res * k, df.oy - df.res * k

    def search(self, center, pts, r_xy, r_th, d_th=math.radians(1.5), top=5):
        """center 주변 ±r_xy, ±r_th에서 점수(평균 근접도)가 높은 자세 top개 [(점수, 자세), ...]."""
        n = int(round(r_xy / self.step))
        offs = np.arange(-n, n + 1)
        h, w = self.L.shape
        cands = []
        for th in center[2] + np.arange(-r_th, r_th + 1e-9, d_th):
            X, Y, _, _ = transform((center[0], center[1], th), pts)
            ix = np.floor((X - self.ox) / self.step).astype(int)
            iy = np.floor((Y - self.oy) / self.step).astype(int)
            IX = np.clip(ix[:, None, None] + offs[None, None, :], 0, w - 1)
            IY = np.clip(iy[:, None, None] + offs[None, :, None], 0, h - 1)
            sc = self.L[IY, IX].mean(0)                                       # (dy, dx)
            j = np.unravel_index(np.argmax(sc), sc.shape)
            cands.append((float(sc[j]), np.array([center[0] + offs[j[1]] * self.step,
                                                  center[1] + offs[j[0]] * self.step, wrap(th)])))
        cands.sort(key=lambda c: -c[0])
        return cands[:top]


class ScanMatchFilter:
    # 기본값은 모듈 상수. ScanMatchFilter(df, x0, sigma=0.06)처럼 인스턴스마다 덮어쓸 수 있다
    SIGMA, CORR, HUBER, TAU, N_BEAMS, GN_ITERS = SIGMA, CORR, HUBER, TAU, N_BEAMS, GN_ITERS
    A_TRANS, A_ROT, K_RW = A_TRANS, A_ROT, K_RW

    def __init__(self, df, x0, sig_xy=0.10, sig_th=math.radians(5), **kw):
        self.df = df
        self.cs = CorrelativeSearch(df)
        for k, v in kw.items():
            if not hasattr(self, k.upper()):
                raise AttributeError(f'모르는 파라미터: {k}')
            setattr(self, k.upper(), v)
        self.s = np.array([0, 0, 0, 1.0])
        self.P = np.diag([1, 1, 1, K_SIG0 ** 2])
        self.reset(x0, sig_xy, sig_th, search=False)

    @property
    def x(self):
        return self.s[:3]

    @property
    def k(self):
        return float(self.s[3])

    def spread(self, P=None):
        P = self.P if P is None else P
        return float(math.sqrt(max(0.0, P[0, 0] + P[1, 1])))

    def reset(self, x0, sig_xy=0.10, sig_th=math.radians(5), search=True):
        """자세를 x0로 둔다(k는 유지). search=True면 다음 스캔에서 주변을 탐색해 바로 맞춘다(/initialpose)."""
        self.s, self.P = self._with_pose(self.s, self.P, np.array(x0, float),
                                         np.diag([sig_xy ** 2, sig_xy ** 2, sig_th ** 2]))
        self.low = self.drop = 0
        self.score = 0.0
        self.score_ref = None
        self.since_search = SEARCH_GAP
        self.hyp = None                 # (s, P, 이긴 횟수, 누적 점수차)
        self.state = 'INIT'
        self.pending_search = (max(0.5, 3 * sig_xy), max(math.radians(20), 3 * sig_th)) if search else None

    @staticmethod
    def _with_pose(s, P, x, P3):
        s, P = s.copy(), P.copy()
        s[:3] = x
        P[:3, :] = 0
        P[:, :3] = 0
        P[:3, :3] = P3
        return s, P

    # ---------- 예측 ----------
    def _predict(self, s, P, u):
        th, k = s[2], s[3]
        c, sn = math.cos(th), math.sin(th)
        ux, uy = k * u[0], k * u[1]
        F = np.eye(4)
        F[0, 2], F[1, 2] = -sn * ux - c * uy, c * ux - sn * uy
        F[0, 3], F[1, 3] = c * u[0] - sn * u[1], sn * u[0] + c * u[1]
        G = np.zeros((4, 3))
        G[:3, :3] = [[c, -sn, 0], [sn, c, 0], [0, 0, 1]]
        tr = math.hypot(u[0], u[1])
        q = np.array([self.A_TRANS * tr + Q_FLOOR[0],
                      0.5 * self.A_TRANS * tr + Q_FLOOR[1],
                      self.A_ROT * abs(u[2]) + 0.3 * self.A_TRANS * tr + Q_FLOOR[2]])
        s = s.copy()
        s[:3] = compose(s[:3], (ux, uy, u[2]))
        P = F @ P @ F.T + G @ np.diag(q ** 2) @ G.T
        P[3, 3] += (self.K_RW ** 2) * tr                  # k는 천천히 변할 수 있다(바닥 재질)
        ev, V = np.linalg.eigh(P[:2, :2])
        if ev.max() > P_MAX_XY ** 2:
            P[:2, :2] = V @ np.diag(np.minimum(ev, P_MAX_XY ** 2)) @ V.T
        return s, P

    def predict(self, u):
        u = np.asarray(u, float)
        self.s, self.P = self._predict(self.s, self.P, u)
        if self.hyp is not None:
            hs, hP = self._predict(self.hyp[0], self.hyp[1], u)
            self.hyp = (hs, hP) + self.hyp[2:]

    # ---------- 관측 ----------
    def match(self, s0, P0, pts):
        """Gauss-Newton MAP 정합. 반환 (상태, 사후 공분산, 사용한 점 수)."""
        z = s0.copy()
        Pinv = np.linalg.inv(P0)
        kk = self.CORR / self.SIGMA ** 2
        a, b, lo, hi = self.TAU
        tau = min(max(a + b * self.spread(P0), lo), hi)
        H = np.zeros((4, 4))
        used = 0
        for _ in range(self.GN_ITERS):
            X, Y, c, s = transform(z, pts)
            d, gx, gy = self.df.value_grad(X, Y)
            inl = d < tau
            used = int(inl.sum())
            if used < 8:
                H[:] = 0
                break
            w = np.where(d < self.HUBER, 1.0, self.HUBER / np.maximum(d, 1e-9)) * inl
            dXdth = -s * pts[:, 0] - c * pts[:, 1]
            dYdth = c * pts[:, 0] - s * pts[:, 1]
            J = np.stack([gx, gy, gx * dXdth + gy * dYdth], 1)            # ∂D/∂(x, y, θ), ∂D/∂k = 0
            Jw = J * w[:, None]
            H = np.zeros((4, 4))
            H[:3, :3] = kk * (Jw.T @ J)
            g = np.zeros(4)
            g[:3] = kk * (Jw.T @ d)
            e = z - s0
            e[2] = wrap(e[2])
            dz = np.linalg.solve(Pinv + H + 1e-9 * np.eye(4), -(g + Pinv @ e))
            # 한 번에 너무 멀리 뛰지 않게 (선형화 범위)
            sc = min(1.0, 0.10 / max(1e-9, math.hypot(dz[0], dz[1])), math.radians(5) / max(1e-9, abs(dz[2])))
            z = z + sc * dz
            z[2] = wrap(z[2])
            if np.abs(dz[:3]).max() < 1e-4:
                break
        P = np.linalg.inv(Pinv + H)
        z[3] = min(max(z[3], 1 - K_LIM), 1 + K_LIM)
        return z, 0.5 * (P + P.T), used

    def score_of(self, x, pts):
        X, Y, _, _ = transform(x, pts)
        return float((self.df.value(X, Y) < HIT).mean())

    def update(self, pts):
        """pts: 빔 끝점 (base 기준) M×2. 반환 상태 OK | WEAK | LOST | RECOVERED | SWITCHED."""
        if len(pts) > self.N_BEAMS:
            pts = pts[np.linspace(0, len(pts) - 1, self.N_BEAMS).astype(int)]
        if self.pending_search is not None:              # /initialpose: 탐색 후 바로 사용
            r = self.pending_search
            self.pending_search = None
            cand = self._search(pts, *r)
            if cand is not None:
                self.s, self.P = cand[0], cand[1]
        z, P, used = self.match(self.s, self.P, pts)
        if used >= 8:
            self.s, self.P = z, P
        sc = self.score_of(self.x, pts)
        self.score = sc
        self.since_search += 1
        self.state = 'OK' if sc >= LOST_SCORE else 'WEAK'

        # 가설 확인: 현재 자세와 같은 스캔으로 비교
        if self.hyp is not None:
            hs, hP, wins, gain = self.hyp
            hz, hP2, hused = self.match(hs, hP, pts)
            hsc = self.score_of(hz[:3], pts)
            if hused >= 8 and hsc > sc and self.df.pose_ok(hz):
                wins, gain = wins + 1, gain + (hsc - sc)
                self.hyp = (hz, hP2, wins, gain)
                if wins >= HYP_N and gain / wins >= HYP_MARGIN:
                    self.s, self.P, self.score = hz, hP2, hsc
                    self.hyp = None
                    self.low = self.drop = 0
                    self.state = 'SWITCHED'
                    return self.state
            else:
                self.hyp = None

        self.low = self.low + 1 if sc < LOST_SCORE else 0
        ref = self.score_ref if self.score_ref is not None else sc
        self.drop = self.drop + 1 if sc < ref - DROP else 0
        if self.low >= LOST_N:
            self.state = 'LOST'
        if (self.low >= LOST_N or self.drop >= DROP_N) and self.hyp is None and self.since_search >= SEARCH_GAP:
            r = (1.5, math.radians(45)) if self.low >= LOST_N else (1.5, math.radians(30))
            cand = self._search(pts, *r)
            if cand is not None and cand[2] > sc + HYP_MARGIN:
                self.hyp = (cand[0], cand[1], 0, 0.0)
        if self.state == 'OK' and self.drop == 0:
            # 평소 점수: 느린 이동 평균 (환경마다 다르다 — 시뮬 0.95~1.0, 실차 열린 방은 더 낮음)
            self.score_ref = sc if self.score_ref is None else 0.95 * self.score_ref + 0.05 * sc
        return self.state

    def _search(self, pts, r_xy, r_th):
        """상관 탐색 상위 후보들을 GN으로 다듬어 가장 좋은 (상태, 공분산, 점수). 없으면 None."""
        self.since_search = 0
        sub = pts[np.linspace(0, len(pts) - 1, min(60, len(pts))).astype(int)]
        best = None
        P3 = np.diag([0.05 ** 2, 0.05 ** 2, math.radians(3) ** 2])
        for _, cx in self.cs.search(self.x.copy(), sub, r_xy, r_th):
            s0, P0 = self._with_pose(self.s, self.P, cx, P3)
            z, P, used = self.match(s0, P0, pts)
            if used < 8 or not self.df.pose_ok(z):
                continue
            sc = self.score_of(z[:3], pts)
            if best is None or sc > best[2]:
                best = (z, P, sc)
        return best
