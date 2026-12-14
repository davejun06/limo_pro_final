"""스캔매칭·포즈 그래프 최적화로 지도를 만드는 계산에 사용 (mapper_node.py 가 호출)"""
import math

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

RES = 0.025
KF_DIST, KF_ANG = 0.10, math.radians(5)
MISS_LEN = 3.0
MATCH_RANGE = 6.0           # 스캔매칭에 쓰는 거리(먼 점 = 방 바깥·사람이 많고 각도 오차가 커짐)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def se2(x, y, t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1.0]])


def compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])])


def relative(a, b):
    """a 기준 b의 자세 (a⁻¹ ∘ b)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2])])


def transform(P, x):
    c, s = math.cos(x[2]), math.sin(x[2])
    return np.stack([x[0] + c * P[:, 0] - s * P[:, 1], x[1] + s * P[:, 0] + c * P[:, 1]], 1)


def voxel(P, v=0.03):
    if not len(P):
        return P
    k = np.floor(P / v).astype(np.int64)
    _, i = np.unique(k[:, 0] * 1000003 + k[:, 1], return_index=True)
    return P[i]


class Submap:
    """점 모음 + KD-tree + 점별 법선(이웃 PCA). 점-직선 ICP의 대상."""

    def __init__(self, P, k=8):
        self.P = P
        self.ok = len(P) >= 30
        if not self.ok:
            return
        self.tree = cKDTree(P)
        kk = min(k, len(P))
        _, nb = self.tree.query(P, k=kk)
        Q = P[nb] - P[nb].mean(1, keepdims=True)
        C = np.einsum('nki,nkj->nij', Q, Q)
        w, V = np.linalg.eigh(C)
        self.N = V[:, :, 0]                                   # 가장 작은 고유값 방향 = 법선
        self.flat = w[:, 0] / np.maximum(w[:, 1], 1e-12) < 0.2  # 직선성이 낮은 점(모서리·잡음)은 점-점으로

    def match(self, src, x0, iters=25, d0=0.30, d1=0.06, huber=0.02):
        """src(로봇 기준 점)를 이 국소 지도에 맞추는 자세 x(세계). → (x, 인라이어 비율, 평균 오차, 헤시안 3×3)."""
        x = np.array(x0, float)
        dmax = d0
        H = np.zeros((3, 3))
        for it in range(iters):
            P = transform(src, x)
            d, j = self.tree.query(P, distance_upper_bound=dmax)
            m = np.isfinite(d)
            if m.sum() < 20:
                return x, 0.0, 1e9, np.zeros((3, 3))
            p, q, n = P[m], self.P[j[m]], self.N[j[m]].copy()
            pt = ~self.flat[j[m]]
            r_l = np.einsum('ij,ij->i', n, p - q)
            # 직선성 낮은 점: 점-점(법선 = 차이 방향)
            dv = p[pt] - q[pt]
            nn = np.linalg.norm(dv, axis=1)
            n[pt] = np.where(nn[:, None] > 1e-9, dv / np.maximum(nn[:, None], 1e-9), n[pt])
            r = r_l.copy()
            r[pt] = nn
            sx, sy = p[:, 0] - x[0], p[:, 1] - x[1]
            J = np.stack([n[:, 0], n[:, 1], -n[:, 0] * sy + n[:, 1] * sx], 1)
            w = np.where(np.abs(r) <= huber, 1.0, huber / np.maximum(np.abs(r), 1e-9))
            H = (J * w[:, None]).T @ J
            g = (J * w[:, None]).T @ r
            dx = -np.linalg.solve(H + np.eye(3) * 1e-6, g)
            x += dx
            x[2] = wrap(x[2])
            dmax = max(d1, dmax * 0.75)
            if it > 4 and abs(dx[0]) < 1e-4 and abs(dx[1]) < 1e-4 and abs(dx[2]) < 1e-4 and dmax <= d1:
                break
        P = transform(src, x)
        d, _ = self.tree.query(P, distance_upper_bound=0.05)
        ok = np.isfinite(d)
        return x, float(ok.mean()), float(d[ok].mean()) if ok.any() else 1e9, H


class Graph:
    """SE(2) 포즈 그래프. 간선 (i, j, z(j의 i기준 자세), 정보 3×3, 강건 여부)."""

    def __init__(self):
        self.x = []
        self.edges = []

    def add_node(self, x):
        self.x.append(np.array(x, float))
        return len(self.x) - 1

    def add_edge(self, i, j, z, info, robust=False, kind='odom'):
        self.edges.append([i, j, np.array(z, float), np.array(info, float), robust, kind])
        return len(self.edges) - 1

    def residual(self, e, X=None):
        X = self.x if X is None else X
        i, j, z = e[0], e[1], e[2]
        r = relative(X[i], X[j])
        c, s = math.cos(z[2]), math.sin(z[2])
        dt = r[:2] - z[:2]
        return np.array([c * dt[0] + s * dt[1], -s * dt[0] + c * dt[1], wrap(r[2] - z[2])])

    def optimize(self, iters=10, huber=2.0, tol=1e-5):
        """희소 Gauss-Newton(간선 전체를 numpy 로 한 번에). 루프 간선은 Huber 가중."""
        n = len(self.x)
        if n < 2 or not self.edges:
            return
        X = np.array(self.x)
        I = np.array([e[0] for e in self.edges])
        Jn = np.array([e[1] for e in self.edges])
        Z = np.array([e[2] for e in self.edges])
        Om = np.array([e[3] for e in self.edges])
        rob = np.array([e[4] for e in self.edges])
        m = len(self.edges)
        base = np.arange(3)
        for _ in range(iters):
            xi, xj = X[I], X[Jn]
            ci, si = np.cos(xi[:, 2]), np.sin(xi[:, 2])
            cz, sz = np.cos(Z[:, 2]), np.sin(Z[:, 2])
            dx, dy = xj[:, 0] - xi[:, 0], xj[:, 1] - xi[:, 1]
            # Ri^T dt
            u = ci * dx + si * dy
            v = -si * dx + ci * dy
            du, dv = u - Z[:, 0], v - Z[:, 1]
            err = np.stack([cz * du + sz * dv, -sz * du + cz * dv,
                            (xj[:, 2] - xi[:, 2] - Z[:, 2] + np.pi) % (2 * np.pi) - np.pi], 1)
            # d(Ri^T dt)/dθi = [-si dx + ci dy, -ci dx - si dy] = [v, -u]
            RzRi = np.empty((m, 2, 2))
            RzRi[:, 0, 0] = cz * ci - sz * si
            RzRi[:, 0, 1] = cz * si + sz * ci
            RzRi[:, 1, 0] = -sz * ci - cz * si
            RzRi[:, 1, 1] = -sz * si + cz * ci
            A = np.zeros((m, 3, 3))
            B = np.zeros((m, 3, 3))
            A[:, :2, :2] = -RzRi
            A[:, 0, 2] = cz * v + sz * (-u)
            A[:, 1, 2] = -sz * v + cz * (-u)
            A[:, 2, 2] = -1
            B[:, :2, :2] = RzRi
            B[:, 2, 2] = 1
            W = Om.copy()
            if rob.any():
                chi = np.sqrt(np.maximum(np.einsum('ni,nij,nj->n', err, Om, err), 0))
                sc = np.where(rob & (chi > huber), huber / np.maximum(chi, 1e-12), 1.0)
                W *= sc[:, None, None]
            b = np.zeros(3 * n)
            rows, cols, vals = [], [], []
            for (a_idx, Ja) in ((I, A), (Jn, B)):
                g = np.einsum('nji,njk,nk->ni', Ja, W, err)
                np.add.at(b, (3 * a_idx[:, None] + base).ravel(), g.ravel())
                for (c_idx, Jc) in ((I, A), (Jn, B)):
                    blk = np.einsum('nji,njk,nkl->nil', Ja, W, Jc)
                    rows.append(np.repeat(3 * a_idx[:, None] + base, 3, axis=1).ravel())
                    cols.append(np.tile(3 * c_idx[:, None] + base, (1, 3)).ravel())
                    vals.append(blk.ravel())
            rows.append(base)
            cols.append(base)
            vals.append(np.full(3, 1e9))
            Hm = sparse.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * n, 3 * n))
            d = spsolve(Hm, -b).reshape(n, 3)
            X += d
            X[:, 2] = (X[:, 2] + np.pi) % (2 * np.pi) - np.pi
            if np.abs(d).max() < tol:
                break
        self.x = [X[k] for k in range(n)]


class GraphSLAM:
    def __init__(self, sig_odom_t=0.02, sig_odom_per_m=0.05, sig_odom_r=math.radians(0.5), sig_odom_r_per_rad=0.06,
                 sm_sigma=0.02, sm_neff=25.0, submap_len=3.0, loop_gap=8.0, loop_radius=2.0, loop_every=5,
                 loop_inlier=0.6, loop_inlier_base=0.45, loop_err=0.035, loop_drift=0.06):
        self.g = Graph()
        self.kf = []               # dict(odom, s, lo(레이저 원점 base), hits(base), miss(각 base), mpts(매칭용 base 점))
        self.s = 0.0
        self.last_odom = None
        self.sig = (sig_odom_t, sig_odom_per_m, sig_odom_r, sig_odom_r_per_rad)
        self.sm_sigma, self.sm_neff = sm_sigma, sm_neff
        self.submap_len = submap_len
        self.loop_gap, self.loop_radius, self.loop_every = loop_gap, loop_radius, loop_every
        self.loop_inlier, self.loop_err, self.loop_drift = loop_inlier, loop_err, loop_drift
        self.loop_inlier_base = loop_inlier_base
        self.n_loop = 0
        self.n_loop_rej = 0
        self.n_sm_fail = 0
        self.last_loop_try = -999
        self.log = []

    # ---------- 키프레임 ----------
    def add(self, odom, lo, hits, miss):
        """odom 자세(x, y, yaw)로 스캔 하나. 키프레임이 되면 True."""
        odom = np.array(odom, float)
        if self.last_odom is not None:
            d = relative(self.last_odom, odom)
            if math.hypot(d[0], d[1]) < KF_DIST and abs(d[2]) < KF_ANG:
                return False
        mp = hits[np.hypot(hits[:, 0] - lo[0], hits[:, 1] - lo[1]) < MATCH_RANGE] if len(hits) else hits
        k = dict(odom=odom, lo=tuple(lo), hits=hits, miss=miss, mpts=voxel(mp, 0.03))
        if not self.kf:
            k['s'] = 0.0
            self.kf.append(k)
            self.g.add_node(odom)
            self.last_odom = odom
            return True
        prev = self.kf[-1]
        dz = relative(prev['odom'], odom)
        self.s += math.hypot(dz[0], dz[1])
        k['s'] = self.s
        i = len(self.kf)
        pred = compose(self.g.x[i - 1], dz)
        self.kf.append(k)
        self.g.add_node(pred)
        # odom 제약
        st = self.sig[0] + self.sig[1] * math.hypot(dz[0], dz[1])
        sr = self.sig[2] + self.sig[3] * abs(dz[2]) + 0.02 * math.hypot(dz[0], dz[1])
        self.g.add_edge(i - 1, i, dz, np.diag([1 / st ** 2, 1 / st ** 2, 1 / sr ** 2]), kind='odom')
        # 스캔매칭 제약: 최근 submap_len m 의 키프레임 점(현재 추정 자세로 세계 좌표)
        ref = self._local(i - 1, self.submap_len, back_only=True)
        sm = Submap(ref) if len(ref) else None
        if sm is not None and sm.ok and len(k['mpts']) >= 30:
            x, fit, err, H = sm.match(k['mpts'], pred)
            corr = relative(pred, x)
            if fit > 0.5 and err < 0.04 and math.hypot(corr[0], corr[1]) < 0.15 and abs(corr[2]) < math.radians(8):
                z = relative(self.g.x[i - 1], x)
                info = self._sm_info(H, len(k['mpts']))
                self.g.add_edge(i - 1, i, z, info, kind='scan')
                self.g.x[i] = x
            else:
                self.n_sm_fail += 1
        self.last_odom = odom
        # 루프 닫힘
        if i - self.last_loop_try >= self.loop_every:
            self._try_loop(i)
        return True

    def _sm_info(self, H, n):
        """ICP 헤시안(점 n개, σ)을 n_eff 개 독립 점 수준으로 낮춘 정보 행렬(점들이 서로 상관 → 과신 방지)."""
        Om = H / self.sm_sigma ** 2 * (self.sm_neff / max(n, 1))
        return 0.5 * (Om + Om.T) + np.eye(3) * 1e-3

    def _world(self, i):
        k = self.kf[i]
        return transform(k['mpts'], self.g.x[i])

    def _local(self, i, length, back_only=False):
        s0 = self.kf[i]['s']
        idx = [j for j in range(len(self.kf)) if (s0 - length <= self.kf[j]['s'] <= s0 if back_only
                                                   else abs(self.kf[j]['s'] - s0) <= length)]
        if not idx:
            return np.zeros((0, 2))
        return voxel(np.concatenate([self._world(j) for j in idx]), 0.03)

    # ---------- 루프 ----------
    def _try_loop(self, i):
        self.last_loop_try = i
        xi = self.g.x[i]
        si = self.kf[i]['s']
        best = None
        for j in range(len(self.kf)):
            if si - self.kf[j]['s'] < self.loop_gap:
                break
            d = math.hypot(self.g.x[j][0] - xi[0], self.g.x[j][1] - xi[1])
            if d < self.loop_radius and (best is None or d < best[1]):
                best = (j, d)
        if best is None:
            return
        j = best[0]
        tgt = Submap(self._local(j, 2.5))
        if not tgt.ok:
            return
        # 원천: 현재 키프레임과 직전 몇 개(현재 기준 좌표)
        src = [self.kf[i]['mpts']]
        for q in range(max(0, i - 4), i):
            src.append(transform(self.kf[q]['mpts'], relative(xi, self.g.x[q])))
        src = voxel(np.concatenate(src), 0.03)
        if len(src) < 50:
            return
        # 먼저 현재 추정에서 출발해 맞춘다(프런트엔드 누적 오차는 보통 수십 cm 이하라 여기서 수렴).
        # 덕트 주름·직선 통로는 다른 초기값에서 진행 방향으로 엉뚱한 자리(약 0.3 m)가 점수가 더 높게 나올 수 있어서
        # (시뮬: 그 해를 골라 루프 보정 0.3 m 오차) 여러 초기값은 이게 실패할 때만 쓰고, 그때는 해가 하나로 모일 때만 받는다.
        x, fit, err, H = tgt.match(src, xi, iters=30, d0=0.5)
        # 추정에서 출발한 해는 기준을 낮춘다(원천 스캔 뒤쪽은 대상 국소 지도에 없어 인라이어가 0.6 근처 — 시뮬 0.59에서 탈락 → 엉뚱한 해 선택)
        multi = not (fit >= self.loop_inlier_base and err <= self.loop_err)
        if multi:
            cands = []
            for dth in (0.0, math.radians(-6), math.radians(6)):
                for dxy in ((0.25, 0), (-0.25, 0), (0, 0.25), (0, -0.25), (0, 0)):
                    xc, fc, ec, Hc = tgt.match(src, compose(xi, (dxy[0], dxy[1], dth)), iters=30, d0=0.5)
                    cands.append((fc, xc, ec, Hc))
            fit, x, err, H = max(cands, key=lambda c: c[0])
        corr = relative(xi, x)
        drift = si - self.kf[j]['s']
        lim_t = 0.15 + self.loop_drift * drift
        lim_r = math.radians(3) + 0.02 * drift * math.radians(5)
        ok = (fit >= (self.loop_inlier if multi else self.loop_inlier_base) and err <= self.loop_err
              and math.hypot(corr[0], corr[1]) <= lim_t
              and abs(corr[2]) <= lim_r)
        if ok and multi:          # 점수가 비슷한(0.05 안) 다른 해가 10 cm 넘게 떨어져 있으면 모호 → 버림
            for c in cands:
                if c[0] >= fit - 0.05 and math.hypot(*(c[1][:2] - x[:2])) > 0.10:
                    ok = False
                    break
        self.log.append(dict(i=i, j=j, fit=fit, err=err, corr=corr, ok=ok))
        if not ok:
            self.n_loop_rej += 1
            return
        z = relative(self.g.x[j], x)
        # 루프 정보: 헤시안 기반(모호한 방향은 약하게) — 국소 지도 j 를 기준으로 한 상대 자세
        info = self._sm_info(H, len(src))
        ei = self.g.add_edge(j, i, z, info, robust=True, kind='loop')
        self.g.optimize(iters=8)
        e = self.g.edges[ei]
        r = self.g.residual(e)
        if math.hypot(r[0], r[1]) > 0.10 or abs(r[2]) > math.radians(3):   # 다른 제약과 안 맞음 → 버리고 다시
            self.g.edges.pop(ei)
            self.g.optimize(iters=8)
            self.n_loop_rej += 1
            self.log[-1]['ok'] = False
            return
        self.n_loop += 1

    # ---------- 결과 ----------
    def finish(self):
        if len(self.kf) >= 2:
            self.g.optimize(iters=15)

    def poses(self):
        return np.array(self.g.x)

    def raster(self, P=None, occ_ratio=0.3, min_hit=1):
        """최적화 자세로 칸별 맞음/통과 횟수 → (img(pgm 값: 0 벽, 254 빈칸, 205 모름), x0, y0)."""
        P = self.poses() if P is None else P
        allh = [transform(self.kf[i]['hits'], P[i]) for i in range(len(P))]
        Q = np.concatenate(allh + [P[:, :2]])
        x0, y0 = Q.min(0) - MISS_LEN - 0.5
        x1, y1 = Q.max(0) + MISS_LEN + 0.5
        nx, ny = int((x1 - x0) / RES) + 1, int((y1 - y0) / RES) + 1
        hit = np.zeros(nx * ny, np.int32)
        thr = np.zeros(nx * ny, np.int32)
        for i in range(len(P)):
            c, s = math.cos(P[i, 2]), math.sin(P[i, 2])
            lo = self.kf[i]['lo']
            ox, oy = P[i, 0] + c * lo[0] - s * lo[1], P[i, 1] + s * lo[0] + c * lo[1]
            hp = allh[i]
            mdir = self.kf[i]['miss'] + P[i, 2]
            mp = np.stack([ox + MISS_LEN * np.cos(mdir), oy + MISS_LEN * np.sin(mdir)], 1)
            ends = np.concatenate([hp, mp])
            if not len(ends):
                continue
            # 히트점 칸 직전까지만 통과로 센다(끝점 칸 제외)
            d = np.hypot(ends[:, 0] - ox, ends[:, 1] - oy)
            dd = np.where(np.arange(len(ends)) < len(hp), np.maximum(d - RES, 0), d)
            n = np.maximum((dd / (RES * 0.7)).astype(int), 1)
            idx = np.repeat(np.arange(len(ends)), n)
            frac = np.concatenate([np.arange(k) / k for k in n]) * (dd / np.maximum(d, 1e-9))[idx]
            fx = ((ox + frac * (ends[idx, 0] - ox) - x0) / RES).astype(int)
            fy = ((oy + frac * (ends[idx, 1] - oy) - y0) / RES).astype(int)
            ok = (fx >= 0) & (fx < nx) & (fy >= 0) & (fy < ny)
            thr[np.unique(fy[ok] * nx + fx[ok])] += 1
            hx = ((hp[:, 0] - x0) / RES).astype(int)
            hy = ((hp[:, 1] - y0) / RES).astype(int)
            ok = (hx >= 0) & (hx < nx) & (hy >= 0) & (hy < ny)
            hit[np.unique(hy[ok] * nx + hx[ok])] += 1
        hit, thr = hit.reshape(ny, nx), thr.reshape(ny, nx)
        img = np.full((ny, nx), 205, np.uint8)
        img[thr > 0] = 254
        occ = (hit >= min_hit) & (hit >= occ_ratio * (hit + thr))
        img[occ] = 0
        return img, x0, y0, hit, thr
