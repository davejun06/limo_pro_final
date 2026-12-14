"""경로 추종 제어: 지연 보상 + 곡률 피드포워드 + LQR 오차 피드백.

원본 race_driver.py의 pure pursuit(앞 0.35~0.85 m 점을 겨냥)를 참고해 새로 설계한 모듈이다.
pure pursuit는 '지금 자세'에서 앞점을 겨냥하므로 명령이 실제로 먹는 0.14 s 뒤에는 이미 늦고,
커브에서는 겨냥점이 안쪽에 있어 코너를 깎는다. 여기서는 세 단계로 나눈다.

1) 지연 보상: 지금 보내는 명령은 delay 초 뒤부터 먹는다. 그 사이 차는 이미 보낸 명령대로 움직이므로
   명령 기록(시각, 속도, 곡률)으로 delay 뒤의 자세·실제 곡률을 미리 계산한다(예측 자세).
2) 피드포워드: 예측 자세를 경로에 투영한 점의 곡률(조향 지연만큼 앞에서 읽음)을 그대로 낸다.
   경로를 정확히 타고 있으면 피드백은 0이고 명령 = 경로 곡률이다.
3) LQR: 상태 [횡오차 e, 방향오차 eψ, 실제곡률 − 기준곡률], 입력 = 명령곡률 − 기준곡률.
   e' = e + v·dt·eψ,  eψ' = eψ + v·dt·δκ,  δκ' = δκ + (dt/τ)(u − δκ)   (τ = 조향 1차 지연)
   속도마다 이산 리카티 방정식을 풀어 이득표를 미리 만들고, 예측 속도로 보간해서 쓴다.

입력 경로는 local planner의 열린 경로(P: N×2, v: 속도 프로파일). 좌표 기준점은 후륜축(rear 오프셋).
"""
import math
from collections import deque

import numpy as np
from scipy.linalg import solve_discrete_are


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class PathRef:
    """열린 경로 하나: 호길이 s, 방향 θ(s), 곡률 κ(s), 속도 v(s). 투영·보간."""

    def __init__(self, P, v, smooth=0.15):
        P = np.asarray(P, float)
        d = np.hypot(*np.diff(P, axis=0).T)
        keep = np.concatenate([[True], d > 1e-4])          # 겹친 점 제거
        P, v = P[keep], np.asarray(v, float)[keep]
        self.P, self.v = P, v
        seg = np.diff(P, axis=0)
        self.seg_len = np.hypot(seg[:, 0], seg[:, 1])
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.th_seg = np.arctan2(seg[:, 1], seg[:, 0])
        th = np.unwrap(self.th_seg)
        # 곡률: 방향을 호길이로 미분(구간 중앙 기준) 후 smooth(m) 폭 이동평균 — 이산 꺾임 잡음 억제
        sm = 0.5 * (self.s[:-1] + self.s[1:])
        if len(th) >= 3:
            k = np.gradient(th, sm)
            w = max(1, int(round(smooth / max(np.median(self.seg_len), 1e-3))))
            if w > 1:
                ker = np.ones(w) / w
                k = np.convolve(np.pad(k, (w // 2, w - 1 - w // 2), mode='edge'), ker, mode='valid')
        else:
            k = np.zeros(len(th))
        self.sm, self.th, self.k = sm, th, k

    @property
    def length(self):
        return float(self.s[-1])

    def project(self, x, y):
        """가장 가까운 구간에 수직 투영 → (s, e(왼쪽 +), θ). 경로 밖(앞뒤)은 끝 구간 연장선."""
        A = self.P[:-1]
        sv = self.P[1:] - A
        L2 = np.maximum(self.seg_len ** 2, 1e-12)
        t = ((x - A[:, 0]) * sv[:, 0] + (y - A[:, 1]) * sv[:, 1]) / L2
        tc = np.clip(t, 0.0, 1.0)
        Q = A + sv * tc[:, None]
        i = int(np.argmin(np.hypot(Q[:, 0] - x, Q[:, 1] - y)))
        if i == 0 and t[0] < 0 or i == len(A) - 1 and t[-1] > 1:
            tt = t[i]                                     # 끝 연장
        else:
            tt = tc[i]
        px, py = A[i] + sv[i] * tt
        c, s_ = math.cos(self.th_seg[i]), math.sin(self.th_seg[i])
        e = -(x - px) * s_ + (y - py) * c
        return float(self.s[i] + tt * self.seg_len[i]), float(e), float(self.th_seg[i])

    def kappa(self, s):
        return float(np.interp(s, self.sm, self.k))

    def heading(self, s):
        return float(np.interp(s, self.sm, self.th))

    def point(self, s):
        return np.array([np.interp(s, self.s, self.P[:, 0]), np.interp(s, self.s, self.P[:, 1])])

    def speed(self, s):
        return float(np.interp(s, self.s, self.v))


class Tracker:
    def __init__(self, wb, kmax, a_lat, rear, delay=0.14, tau_steer=0.08, tau_v=0.15, dt=0.025,
                 q_e=1 / 0.08 ** 2, q_psi=1 / 0.25 ** 2, q_k=0.0, r=10.0, e_sat=0.5, psi_sat=0.7,
                 w_min=0.3, w_gain=0.5, w_max=0.7, w_off=0.0, v_on_ff=True, k_rate=8.0, lp_min=0.3, lp_gain=0.5, lp_max=0.6, min_len=0.35):
        self.wb, self.kmax, self.a_lat, self.rear = wb, kmax, a_lat, rear
        self.delay, self.tau_steer, self.tau_v, self.dt = delay, tau_steer, tau_v, dt
        self.e_sat, self.psi_sat = e_sat, psi_sat
        self.w_min, self.w_gain, self.w_max, self.w_off = w_min, w_gain, w_max, w_off
        self.v_on_ff, self.k_rate = v_on_ff, k_rate
        self.lp_min, self.lp_gain, self.lp_max = lp_min, lp_gain, lp_max
        self.min_len = min_len
        self.k_prev, self.t_cmd = 0.0, None
        self.hist = deque()          # 보낸 명령 (시각, v, κ)
        self.k_act = 0.0             # 내부 모델: 지금 실제 곡률(조향)
        self.t_last = None
        self.path = None
        self.path_id = None
        # 속도별 LQR 이득표
        self.vs = np.linspace(0.05, 1.3, 26)
        Q = np.diag([q_e, q_psi, q_k])
        a = min(1.0, dt / tau_steer)
        G = []
        for v in self.vs:
            A = np.array([[1, v * dt, 0], [0, 1, v * dt], [0, 0, 1 - a]])
            B = np.array([[0], [0], [a]])
            X = solve_discrete_are(A, B, Q, np.array([[r]]))
            G.append((np.linalg.solve(B.T @ X @ B + r, B.T @ X @ A)).ravel())
        self.G = np.array(G)
        self.info = {}

    # ---------- 명령 기록·내부 모델 ----------
    def active(self, t):
        """시각 t에 차에 먹고 있는 명령(= t − delay 이전 마지막 명령). 없으면 None."""
        c = None
        for (ti, v, k) in self.hist:
            if ti + self.delay <= t:
                c = (v, k)
            else:
                break
        return c

    def note(self, t, v, k):
        """제어기 밖(탈출 기동·후진·정지)에서 보낸 명령도 기록해 예측이 맞게 한다."""
        self._advance(t)
        self.hist.append((t, float(v), float(k)))
        while len(self.hist) > 2 and self.hist[1][0] + self.delay < t - 0.2:
            self.hist.popleft()

    def _advance(self, t):
        if self.t_last is not None and t > self.t_last:
            c = self.active(t)
            if c is not None:
                self.k_act += (c[1] - self.k_act) * min(1.0, (t - self.t_last) / self.tau_steer)
        self.t_last = t

    def predict(self, t, x, y, yaw, v):
        """delay 뒤의 (x, y, yaw, v, κ) — 이미 보낸 명령으로 적분."""
        h = 0.01
        n = max(1, int(round(self.delay / h)))
        h = self.delay / n
        k = self.k_act
        for i in range(n):
            c = self.active(t + i * h)
            if c is not None:
                k += (c[1] - k) * min(1.0, h / self.tau_steer)
                v += (c[0] - v) * min(1.0, h / self.tau_v)
            x += v * math.cos(yaw) * h
            y += v * math.sin(yaw) * h
            yaw += v * k * h
        return x, y, yaw, v, k

    def gains(self, v):
        v = min(max(v, self.vs[0]), self.vs[-1])
        return np.array([np.interp(v, self.vs, self.G[:, j]) for j in range(3)])

    # ---------- 한 번의 제어 ----------
    def step(self, t, x, y, yaw, v_meas, P, vprof):
        """x, y, yaw = 차 기준점(base_link) 자세. → (v 명령, κ 명령). 경로가 없으면 (0, 0)."""
        self._advance(t)
        if P is None or len(P) < 3:
            # 경로 없음(막힘): 정지. 조향은 직전 값 유지 — 0으로 풀면 피하던 중 직진해 장애물로 들어간다(시뮬 의자 다리)
            self.note(t, 0.0, self.k_prev)
            return 0.0, self.k_prev
        pid = (id(P), len(P), float(P[0][0]), float(P[-1][1]))
        if pid != self.path_id:
            self.path, self.path_id = PathRef(P, vprof), pid
        pr = self.path
        rx, ry = x - self.rear * math.cos(yaw), y - self.rear * math.sin(yaw)
        px, py, pyaw, pv, pk = self.predict(t, rx, ry, yaw, v_meas)
        s, e, _ = pr.project(px, py)
        vg = max(abs(pv), 0.15)
        # 피드포워드: 조향 지연만큼 앞에서 시작하는 구간 [sa, sa + w]의 평균 곡률(= 방향 변화 / 거리).
        # 한 점 곡률은 계획이 바뀔 때마다 튀고(이산 경로 미분 잡음), 계획 경로 시작 부분은 매번 차 자세에
        # 맞춰 다시 그려져 덜 휘므로 앞쪽 구간 평균을 쓴다.
        w = min(self.w_max, max(self.w_min, self.w_gain * vg))
        sa = s + vg * self.tau_steer + self.w_off
        k_ff = (pr.heading(sa + w) - pr.heading(sa)) / w
        # 방향오차 기준: 경로 접선 대신 앞 Lp 현(chord) 방향 − κ·Lp/2(일정 곡률이면 = 접선).
        # 계획 경로 시작부 접선은 차 방향과 크게 어긋날 수 있어서(corridor 는 시작 방향을 강제하지 않음) 그대로 쓰면
        # 54° 오차 → 최대 조향으로 장애물 쪽으로 꺾였다(시뮬 의자 다리).
        Lp = min(self.lp_max, max(self.lp_min, self.lp_gain * vg))
        q0, q1 = pr.point(s), pr.point(min(s + Lp, pr.length))
        Lc = float(np.hypot(*(q1 - q0)))
        if Lc > 0.05:
            th_ref = math.atan2(q1[1] - q0[1], q1[0] - q0[0]) - k_ff * Lc / 2
        else:
            th_ref = pr.heading(s)
        epsi = wrap(pyaw - th_ref)
        xs = np.array([np.clip(e, -self.e_sat, self.e_sat), np.clip(epsi, -self.psi_sat, self.psi_sat), pk - k_ff])
        u = -float(self.gains(vg) @ xs)
        kap = max(-self.kmax, min(self.kmax, k_ff + u))
        if self.k_rate and self.t_cmd is not None:                 # 명령 곡률 변화율 제한(조향이 못 따라가는 튐 제거)
            dk = self.k_rate * max(t - self.t_cmd, 1e-3)
            kap = min(self.k_prev + dk, max(self.k_prev - dk, kap))
        vref = pr.speed(s + max(0.1, vg * self.tau_v))           # 속도도 1차 지연만큼 앞 값을 낸다
        # 속도 상한은 경로 곡률(피드포워드) 기준: 피드백의 순간 곡률로 깎으면 잡음만큼 느려진다
        kv = abs(k_ff) if self.v_on_ff else abs(kap)
        vcmd = min(vref, math.sqrt(self.a_lat / max(kv, 1e-3)))
        if abs(epsi) > 1.4:
            vcmd = min(vcmd, 0.3)
        if s >= pr.length - 0.02:                              # 경로 끝을 지났으면 정지
            vcmd = 0.0
        if pr.length < self.min_len or vcmd <= 0.0:
            # 막혀서 잘린 짧은 경로·정지 명령: 그 경로의 방향은 의미가 없다. 새로 꺾지 않고 직전 조향 유지
            # (시뮬: 0.13 m 경로를 LQR 로 따라가며 감속하는 동안 최대 조향 → 의자 다리에 충돌).
            kap = self.k_prev
        self.k_prev, self.t_cmd = kap, t
        self.note(t, vcmd, kap)
        self.info = dict(e=e, epsi=epsi, k_ff=k_ff, u=u, s=s)
        return vcmd, kap
