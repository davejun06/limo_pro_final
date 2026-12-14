"""지도 도구: 점유 격자 지도(pgm/yaml) → 통행 가능 칸·벽까지 거리, 닫힌 곡선 곡률.

원본 raceline.py 안에 있던 GridMap·resample_open·curvature를 그대로 옮긴 것이다(레이스라인 생성 부분은
raceline_optimizer.py로 교체). drive_node·local_planner·controller가 지도 읽기에 쓴다.
"""
import math
import os

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage


class GridMap:
    def __init__(self, yml, traj=None, drop_blobs=False, unknown_free=False):
        y = yaml.safe_load(open(yml))
        p = y['image']
        if not os.path.isabs(p):
            p = os.path.join(os.path.dirname(os.path.abspath(yml)), p)
        img = np.array(Image.open(p).convert('L')).astype(np.float32)
        if int(y.get('negate', 0)):
            img = 255 - img
        self.img = img.astype(np.uint8)
        self.res = float(y['resolution'])
        self.ox, self.oy = float(y['origin'][0]), float(y['origin'][1])
        self.H, self.W = img.shape
        occ_p = (255 - img) / 255.0
        self.occ = occ_p > float(y.get('occupied_thresh', 0.65))
        self.blobs = np.zeros_like(self.occ)
        if drop_blobs:
            # 독립된 작은 점유 덩어리(장애물 박스) 제거 -> 레이스라인은 트랙 기준, 회피는 주행 플래너가
            lab, nl = ndimage.label(ndimage.binary_dilation(self.occ, iterations=1), structure=np.ones((3, 3)))
            for i, sl in enumerate(ndimage.find_objects(lab), 1):
                h = (sl[0].stop - sl[0].start) * self.res
                w = (sl[1].stop - sl[1].start) * self.res
                if math.hypot(h, w) < 1.4:
                    self.blobs[sl] |= (lab[sl] == i) & self.occ[sl]
            self.occ &= ~self.blobs
            img = img.copy()
            img[self.blobs] = 254
        free = occ_p < min(float(y.get('free_thresh', 0.25)), 0.1)   # 흰색만 free(205=미관측 제외)
        # 작은 unknown 구멍(매핑 잡음)은 free로 메움, 벽(occupied)은 유지
        free = ndimage.binary_closing(free, iterations=2) & ~self.occ
        # 미관측(unknown) 영역 중 경계 대부분이 free 인 것(트랙 바닥 관측 누락)은 free 로
        # (지도 외곽에 닿거나 벽으로 둘러싸인 섬 내부는 유지)
        unk = ~free & ~self.occ
        lab, nl = ndimage.label(unk, structure=np.ones((3, 3)))
        if nl:
            border = np.zeros_like(unk)
            border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
            touch = np.unique(lab[border & unk])
            ring_free = ndimage.sum(ndimage.binary_dilation(free, np.ones((3, 3))) & unk, lab, np.arange(1, nl + 1))
            ring_occ = ndimage.sum(ndimage.binary_dilation(self.occ, np.ones((3, 3))) & unk, lab, np.arange(1, nl + 1))
            for i in range(1, nl + 1):
                if i in touch:
                    continue
                if ring_free[i - 1] > 3 * ring_occ[i - 1]:
                    free |= lab == i
        free &= ~self.occ
        if traj is not None and len(traj):
            # 매핑 주행 궤적: 차체가 지나간 띠는 free 확정, 그 주변 0.6m 미관측도 free
            tr_mask = np.zeros_like(free)
            # 리셋(Ctrl+R) 등 순간이동 구간은 잇지 않음(벽을 가로지르는 띠 방지)
            cut = np.where(np.hypot(*np.diff(traj, axis=0).T) > 0.3)[0] + 1
            segs = [s for s in np.split(np.asarray(traj), cut) if len(s) >= 2]
            Q = np.vstack([resample_open(s, 0.02) for s in segs]) if segs else np.asarray(traj)
            rr, cc = self.rc(Q)
            rr = np.clip(np.round(rr).astype(int), 0, self.H - 1)
            cc = np.clip(np.round(cc).astype(int), 0, self.W - 1)
            tr_mask[rr, cc] = True
            near = ndimage.distance_transform_edt(~tr_mask) * self.res
            free |= (near <= 0.6) & ~self.occ & (self.img > 100)
            free |= near <= 0.08
        if unknown_free:
            # 주행용: 실제 점유(벽) 셀만 장애물, 미관측은 바닥으로 간주(박스 그늘/내부 등)
            free = ~self.occ
        self.free = free
        self.dist = ndimage.distance_transform_edt(free) * self.res
        dsm = ndimage.gaussian_filter(self.dist, 1.0)
        self.gr, self.gc = np.gradient(dsm)

    def rc(self, P):
        P = np.atleast_2d(P)
        return self.H - 0.5 - (P[:, 1] - self.oy) / self.res, (P[:, 0] - self.ox) / self.res - 0.5

    def xy(self, r, c):
        return np.stack([(np.asarray(c) + 0.5) * self.res + self.ox,
                         (self.H - 0.5 - np.asarray(r)) * self.res + self.oy], -1)

    def samp(self, A, P, order=1):
        r, c = self.rc(P)
        return ndimage.map_coordinates(A, [r, c], order=order, mode='constant', cval=0.0)

    def clear(self, P):
        return self.samp(self.dist, P)

    def grad(self, P):
        g = np.stack([self.samp(self.gc, P), -self.samp(self.gr, P)], 1)
        return g / np.maximum(np.hypot(g[:, 0], g[:, 1]), 1e-9)[:, None]


def resample_open(P, step):
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    t = np.arange(0, d[-1], step)
    return np.stack([np.interp(t, d, P[:, 0]), np.interp(t, d, P[:, 1])], 1)


def curvature(P):
    d1 = (np.roll(P, -1, 0) - np.roll(P, 1, 0)) / 2
    d2 = np.roll(P, -1, 0) - 2 * P + np.roll(P, 1, 0)
    num = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    return num / np.maximum(np.hypot(d1[:, 0], d1[:, 1]) ** 3, 1e-9)


