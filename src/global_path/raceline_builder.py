#!/usr/bin/env python3
"""global_path: 지도 경로를 주면 그 지도의 global path(레이스라인)를 만든다 (ROS 불필요, RViz 클릭 때만 rclpy)

사용:
  python3 src/global_path/raceline_builder.py maps/real/NAME                     # NAME.yaml → NAME_raceline.csv(+ .png)
  python3 src/global_path/raceline_builder.py maps/real/NAME --start X Y YAW     # 출발 자세를 숫자로
  (NAME, NAME.yaml, NAME.pgm 어느 것을 줘도 된다)

두 가지 경우
  A. 우리가 매핑한 지도 (mapper_node.py 가 만든 NAME_traj.csv 있음)
     → raceline_optimizer.py 와 똑같이 처리한다(매핑 궤적 → 중앙선 → 최적화). 출발 = --start 또는 궤적 마지막 줄.
  두 경우 모두 쓴 출발 자세를 NAME_start.csv 에 저장 → localizer_node.py 가 그 자세에서 위치추정을 시작한다
  (레이스라인 0번 점과 위치추정 초기 위치가 자동으로 같아진다. 궤적은 건드리지 않는다).
  B. 받은 지도 (pgm/yaml 만 있음, 예: 조교 제공 지도)
     1) 지도 형식 검사 (localizer_node/raceline_optimizer 이 읽을 수 있는지)
     2) 출발 자세: --start, 없으면 RViz "2D Pose Estimate" 클릭을 기다린다(/map 을 띄워 줌)
     3) 지도에서 한 바퀴 고리 찾기: 출발선(출발점에서 진행 방향에 수직)을 막고, 벽에서 먼 칸을 선호하는
        최단 경로(Dijkstra)로 '출발선 앞 → 트랙 한 바퀴 → 출발선 뒤'를 잇는다 → 진행 방향 순서의 닫힌 고리
     4) 고리를 NAME_traj.csv(첫 줄에 global_path 표시, 마지막 줄 = 출발 자세)로 저장
        → localizer_node.py(초기 위치)·drive_node.py 가 매핑 때와 똑같이 읽는다
     5) raceline_optimizer 으로 최적화 → NAME_raceline.csv
     global_path 가 만든 NAME_traj.csv 는 다시 실행하면 새로 만든다(출발 자세를 바꿀 수 있게).
"""
import argparse
import math
import os
import sys

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage, sparse
from scipy.sparse import csgraph

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'common'))
import terminal_view as ui  # noqa: E402
import raceline_optimizer as tl  # noqa: E402

TAG = 'global_path'            # 지도에서 만든 _traj.csv 의 첫 줄 표시 (localizer_node/drive_node 는 첫 줄을 건너뛴다)


def resolve_map(p):
    """maps/real/NAME | NAME.yaml | NAME.pgm → NAME.yaml"""
    stem, ext = os.path.splitext(p)
    yml = p if ext in ('.yaml', '.yml') else (stem if ext in ('.pgm', '.png') else p) + '.yaml'
    if not os.path.exists(yml):
        raise FileNotFoundError(f'지도 yaml 없음: {yml}')
    return yml


def traj_kind(path):
    """'mapping' = mapper_node 가 만든 궤적, 'map' = raceline_builder 가 지도에서 만든 고리, None = 없음"""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return 'map' if TAG in f.readline() else 'mapping'


# ───────────────────────── 1. 지도 검사 ─────────────────────────
def check_map(yml):
    """(문제, 경고) 목록. 문제 = 이 지도로는 global path 를 못 만든다. 경고 = 다음 단계(localizer_node 등)에서 탈 날 수 있다."""
    bad, warn, rows = [], [], []
    m = yaml.safe_load(open(yml))
    for k in ('image', 'resolution', 'origin'):
        if k not in m:
            bad.append(f'yaml 에 {k} 없음')
    if bad:
        return bad, warn, rows
    img_path = m['image'] if os.path.isabs(m['image']) else os.path.join(os.path.dirname(os.path.abspath(yml)), m['image'])
    if not os.path.exists(img_path):
        return [f'이미지 없음: {img_path}'], warn, rows
    with open(img_path, 'rb') as f:
        if f.read(2) != b'P5':
            warn.append(f'{os.path.basename(img_path)} 가 P5(바이너리) pgm 이 아님 → localizer_node.py 가 못 읽는다 (pgm 으로 변환 필요)')
    g = np.asarray(Image.open(img_path).convert('L'))
    res = float(m['resolution'])
    org = list(m['origin']) + [0, 0, 0]
    rows += [('지도', f'{g.shape[1]}×{g.shape[0]} 칸 · {res} m/칸 · {g.shape[1] * res:.1f}×{g.shape[0] * res:.1f} m'),
             ('origin', f'({org[0]:.3f}, {org[1]:.3f}, yaw {org[2]})')]
    if not 0.01 <= res <= 0.2:
        warn.append(f'해상도 {res} m/칸 이 이상함(보통 0.025~0.05)')
    if abs(float(org[2])) > 1e-6:
        warn.append(f'origin yaw {org[2]} ≠ 0 → 우리 코드는 yaw 를 무시한다(지도·경로·위치추정이 모두 같은 기준이라 주행은 되지만 RViz 의 다른 지도와는 돌아가 보임)')
    if int(m.get('negate', 0)):
        warn.append('negate: 1 → localizer_node.py 는 negate 를 무시하고 어두운 칸을 벽으로 읽는다 (pgm 을 반전해 negate: 0 으로 저장 필요)')
    occ = g < 50                     # localizer_node 기준(어두운 칸 = 벽, 밝은 칸 > 250 = 빈칸)
    free = g > 250
    unk = (g >= 200) & (g <= 210)
    other = ~(occ | free | unk)
    n = g.size
    rows.append(('칸 비율', f'벽 {occ.sum() / n:.1%} · 빈칸 {free.sum() / n:.1%} · 미관측 {unk.sum() / n:.1%} · 그 밖 회색 {other.sum() / n:.1%}'))
    if free.sum() < 100:
        bad.append('빈칸(밝은 칸)이 거의 없음 → 지도 형식 확인(negate, 색)')
    if other.sum() > 0.05 * n:
        warn.append('중간 회색 칸이 많음(확률 지도?) → localizer_node(어두움<50=벽)과 raceline_optimizer(occupied_thresh) 판정이 다를 수 있다')
    return bad, warn, rows


# ───────────────────────── 2. 출발 자세 (RViz 클릭) ─────────────────────────
def pick_start_rviz(tm, timeout=0.0):
    """/map 을 띄우고 RViz '2D Pose Estimate'(/initialpose) 클릭 한 번을 기다린다."""
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from nav_msgs.msg import OccupancyGrid
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

    rclpy.init()
    node = rclpy.create_node('global_path_start')
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    pub = node.create_publisher(OccupancyGrid, '/map', qos)
    msg = OccupancyGrid()
    msg.header.frame_id = 'map'
    msg.info.resolution = float(tm.res)
    msg.info.width, msg.info.height = int(tm.cols), int(tm.rows)
    msg.info.origin.position.x, msg.info.origin.position.y = float(tm.origin[0]), float(tm.origin[1])
    msg.info.origin.orientation.w = 1.0
    grid = np.full((tm.rows, tm.cols), -1, np.int8)
    grid[tm.free] = 0
    grid[tm.occupied] = 100
    msg.data = grid[::-1].ravel().tolist()            # OccupancyGrid 행 0 = 아래
    got = {}

    def on_pose(m):
        q = m.pose.pose.orientation
        got['p'] = (m.pose.pose.position.x, m.pose.pose.position.y,
                    math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
    node.create_subscription(PoseWithCovarianceStamped, '/initialpose', on_pose, 10)
    ui.info('RViz: Fixed Frame = map, Map 표시 topic /map (Durability: Transient Local)')
    ui.info('RViz 위쪽 "2D Pose Estimate" → 출발점을 누르고 진행 방향으로 끌어서 놓기  (취소 Ctrl+C)')
    t0 = t_pub = node.get_clock().now().nanoseconds * 1e-9
    try:
        pub.publish(msg)
        while rclpy.ok() and 'p' not in got:
            rclpy.spin_once(node, timeout_sec=0.1)
            now = node.get_clock().now().nanoseconds * 1e-9
            if now - t_pub > 2.0:
                msg.header.stamp = node.get_clock().now().to_msg()
                pub.publish(msg)
                t_pub = now
            if timeout and now - t0 > timeout:
                break
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    if 'p' not in got:
        raise RuntimeError('RViz 클릭을 받지 못함 (같은 ROS_DOMAIN_ID/ROS_LOCALHOST_ONLY 인 RViz 인지 확인, 또는 --start X Y YAW)')
    return got['p']


# ───────────────────────── 3. 지도 → 한 바퀴 고리 ─────────────────────────
def island_candidates(nlab, edge, res, min_size, inside_frac=0.8, max_pts=40000, top=5):
    """트랙 안쪽 벽 후보: '바깥(지도 가장자리)과 떨어진 벽 덩어리' 중 크기 ≥ min_size 이고
    다른 벽들의 볼록 껍질 안에 inside_frac 이상 들어가는 것 (큰 순서, 최대 top 개).

    실차 지도는 라이다가 덕트 틈으로 새어 바깥 벽이 조각난다. 바깥 벽 조각은 대개 다른 벽들의 껍질 밖
    (지도 가장자리 쪽)에 걸치므로 여기서 빠진다. 남는 것 중 무엇을 감을지는 loop_from_map 이 고리 비용으로 정한다.
    반환: [(라벨, 크기 m), ...]
    """
    from scipy.spatial import Delaunay
    rng = np.random.default_rng(0)
    cand = sorted(((math.hypot(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) * res, i)
                   for i, sl in enumerate(ndimage.find_objects(nlab), 1) if sl is not None and i not in edge),
                  reverse=True)
    wall = np.argwhere(nlab > 0)
    lab_w = nlab[wall[:, 0], wall[:, 1]]
    out = []
    for size, i in cand:
        if size < min_size or len(out) >= top:
            break
        others, mine = wall[lab_w != i], wall[lab_w == i]
        if len(others) < 3:
            out.append((i, size))                        # 벽이 이것 하나뿐(바깥이 지도 가장자리와 붙은 덕트 지도 등)
            continue
        if len(others) > max_pts:
            others = others[rng.choice(len(others), max_pts, replace=False)]
        if len(mine) > 2000:
            mine = mine[rng.choice(len(mine), 2000, replace=False)]
        try:
            frac = float((Delaunay(others).find_simplex(mine) >= 0).mean())
        except Exception:
            continue
        if frac >= inside_frac:
            out.append((i, size))
    return out


def loop_from_map(tm, x0, y0, yaw0, clears=(0.20, 0.15, 0.10, 0.06), min_len=4.0, island_min=1.0, cost_ratio=2.0, log=None):
    """지도에서 출발점을 지나 트랙 안쪽 벽을 한 바퀴 감는 고리를 찾는다.

    안쪽 벽 후보마다: 출발선(안쪽 벽 → 출발점 → 지도 밖)을 막고, 출발선 한쪽에서 반대쪽까지
    최단 경로(비용 = 길이 × (1 + (0.3/벽거리)²), 벽에서 멀수록 싸다)를 구한다. 출발선을 막았으므로
    이 경로는 반드시 안쪽 벽을 감는다. 고르기: 비용이 가장 싼 고리의 cost_ratio 배 이내인 후보 중 가장 큰 벽 덩어리
    (바깥 벽 조각을 감으려면 벽 틈으로 방 밖을 돌아야 해서 몇 배 비싸다 → 빠짐.
     출발점 옆 잡동사니를 감는 고리는 싸지만 덩어리가 작다 → 안쪽 벽(칸막이)이 뽑힘).
    clears: 경로가 지나갈 최소 벽거리[m]. 큰 값부터(좁은 틈으로 새지 않게), 안 되면 낮춘다.
    island_min: 이 크기[m] 이상인 벽 덩어리만 안쪽 벽 후보(그보다 작으면 장애물 박스·잡음).
    반환: (고리 N×2 — 출발점 근처에서 시작해 yaw 쪽으로 도는 순서, 사용한 최소 벽거리)
    """
    D = tm.dist
    h = np.array([math.cos(yaw0), math.sin(yaw0)])
    S = np.array([x0, y0])
    max_cut = math.hypot(tm.rows, tm.cols) * tm.res
    st8 = np.ones((3, 3), bool)
    if float(tm.clearance(S)[0]) < 0.05:
        raise RuntimeError(f'출발점 ({x0:.2f}, {y0:.2f}) 이 통행 가능한 칸이 아님(벽 위 또는 트랙 밖)')

    def cell(P):
        r, c = tm.to_cell(np.atleast_2d(P))
        return np.round(r).astype(int), np.round(c).astype(int)

    def inside(r, c):
        return (r >= 0) & (r < tm.rows) & (c >= 0) & (c < tm.cols)

    rs, cs = cell(S)
    rs, cs = int(rs[0]), int(cs[0])
    why = '출발점 주변이 막혀 있음(최소 벽거리 0.06 m 도 안 됨)'
    for mc in clears:
        ok = D >= mc
        lab, _ = ndimage.label(ok, structure=st8)
        if not lab[rs, cs]:
            continue
        comp = lab == lab[rs, cs]
        nlab, _ = ndimage.label(~ok, structure=st8)
        edge = set(np.unique(np.concatenate([nlab[0], nlab[-1], nlab[:, 0], nlab[:, -1]])).tolist()) - {0}
        cands = island_candidates(nlab, edge, tm.res, island_min + 2 * mc)
        if not cands:
            why = f'트랙 안쪽 벽(다른 벽들에 둘러싸인 {island_min} m 이상 벽 덩어리)을 못 찾음 — 닫힌 트랙 지도인지 확인'
            continue
        # 8-이웃 그래프 재료 (후보마다 출발선만 다르다)
        w = 1.0 + (0.3 / np.maximum(D, tm.res)) ** 2
        found = []
        for isl, size in cands:
            # 출발선: 출발점에서 가장 가까운 안쪽 벽 칸 ← S → 반대쪽으로 지도 가장자리 덩어리(바깥)·지도 밖까지
            _, (ir, ic) = ndimage.distance_transform_edt(nlab != isl, return_indices=True)
            T = tm.to_world(ir[rs, cs], ic[rs, cs])
            u = (T - S) / max(np.linalg.norm(T - S), 1e-9)
            t_out = 0.0
            while t_out < max_cut:
                r, c = cell(S - t_out * u)
                if not inside(r, c)[0] or nlab[r[0], c[0]] in edge:
                    break
                t_out += tm.res / 2
            span = np.arange(-t_out - 2 * tm.res, np.linalg.norm(T - S) + 2 * tm.res + 1e-9, tm.res / 2)[:, None] * u
            side = np.array([-u[1], u[0]])               # 출발선에 수직(두께 ±2칸, 씨앗 방향)
            cut = np.zeros_like(comp)
            for v in np.arange(-2.0, 2.0 + 1e-9, 0.5) * tm.res:
                rr, cc = cell(S + v * side + span)
                k = inside(rr, cc)
                cut[rr[k], cc[k]] = True
            free = comp & ~cut
            seeds = []
            for sgn in (1, -1):
                for d in np.arange(3, 13) * tm.res:
                    r, c = cell(S + sgn * d * side)
                    if inside(r, c)[0] and free[r[0], c[0]]:
                        seeds.append((r[0], c[0]))
                        break
            if len(seeds) < 2:
                why = '출발선 양쪽에 빈칸이 없음(출발점이 벽에 너무 가까움)'
                continue
            idx = -np.ones(free.shape, int)
            idx[free] = np.arange(free.sum())
            ii, jj, ww = [], [], []
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                ra = slice(max(0, -dr), tm.rows - max(0, dr))
                ca = slice(max(0, -dc), tm.cols - max(0, dc))
                rb = slice(max(0, dr), tm.rows - max(0, -dr))
                cb = slice(max(0, dc), tm.cols - max(0, -dc))
                e = free[ra, ca] & free[rb, cb]
                ii.append(idx[ra, ca][e])
                jj.append(idx[rb, cb][e])
                ww.append(math.hypot(dr, dc) * tm.res * 0.5 * (w[ra, ca][e] + w[rb, cb][e]))
            n = int(free.sum())
            G = sparse.coo_matrix((np.concatenate(ww), (np.concatenate(ii), np.concatenate(jj))), shape=(n, n)).tocsr()
            ia, ib = idx[seeds[0]], idx[seeds[1]]
            dist, pred = csgraph.dijkstra(G, directed=False, indices=ia, return_predecessors=True)
            if not np.isfinite(dist[ib]):
                why = '출발선 한쪽에서 안쪽 벽을 돌아 반대쪽으로 오는 길이 없음(통로가 막힘 — 좁은 곳, 지도 구멍)'
                continue
            path = [ib]
            while path[-1] != ia:
                path.append(pred[path[-1]])
            P = tm.to_world(*np.argwhere(free)[path[::-1]].T)   # idx 는 argwhere 순서(행 우선)와 같다
            length = float(np.hypot(*np.diff(P, axis=0).T).sum())
            if length < min_len:
                why = f'찾은 고리가 너무 짧음({length:.1f} m)'
                continue
            found.append((size, float(dist[ib]), length, P))
        if not found:
            continue
        c_min = min(f[1] for f in found)
        pick = max((f for f in found if f[1] <= cost_ratio * c_min), key=lambda f: f[0])
        if log:
            for f in sorted(found, key=lambda f: -f[0]):
                log(f'안쪽 벽 후보 {f[0]:.1f} m → 고리 {f[2]:.1f} m · 비용 {f[1] / c_min:.2f}배' + ('  ← 선택' if f is pick else ''))
        P = pick[3]
        if np.dot(P[min(len(P) - 1, int(0.5 / tm.res))] - S, h) < 0:     # 처음 0.5 m 가 yaw 반대쪽이면 뒤집기
            P = P[::-1]
        return P, mc
    raise RuntimeError(f'한 바퀴 고리를 못 찾음: {why}')


def write_traj(path, P, x0, y0, yaw0):
    """고리 → x,y,yaw csv. 0번 = 출발점, 끝 = 출발 자세 (mapper_node 의 _traj.csv 와 같은 형식)."""
    Q = np.vstack([[x0, y0], P, [x0, y0]])
    d = np.gradient(Q, axis=0)
    yaw = np.arctan2(d[:, 1], d[:, 0])
    yaw[0] = yaw[-1] = yaw0
    with open(path, 'w') as f:
        f.write(f'x,y,yaw  # {TAG}: 지도에서 만든 고리 (매핑 궤적 아님)\n')
        for (x, y), t in zip(Q, yaw):
            f.write(f'{x:.4f},{y:.4f},{math.atan2(math.sin(t), math.cos(t)):.4f}\n')


def write_start(path, x0, y0, yaw0):
    """레이스라인을 만든 출발 자세 → NAME_start.csv. localizer_node.py 가 초기 위치로 읽는다(_traj.csv 보다 새것일 때만)."""
    with open(path, 'w') as f:
        f.write(f'x,y,yaw\n{x0:.4f},{y0:.4f},{yaw0:.4f}\n')
    ui.ok(f'{os.path.basename(path)} 저장 · 출발 ({x0:.3f}, {y0:.3f}, {yaw0:.3f}) → localizer_node 초기 위치 (차를 여기에 이 방향으로 놓는다)')


# ───────────────────────── main ─────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('map', help='지도 경로: maps/real/NAME (또는 NAME.yaml / NAME.pgm)')
    ap.add_argument('--start', nargs=3, type=float, default=None, metavar=('X', 'Y', 'YAW'),
                    help='출발 자세 [m, m, rad]. 없으면: 매핑 궤적 마지막 줄, 궤적 없으면 RViz 클릭')
    ap.add_argument('--from-map', action='store_true', help='매핑 궤적이 있어도 무시하고 지도에서 고리를 찾는다')
    ap.add_argument('--timeout', type=float, default=0.0, help='RViz 클릭 대기 시간 [s] (0 = 계속)')
    ap.add_argument('--margin', type=float, default=0.30, help='벽 여유 [m]')
    ap.add_argument('--kmax', type=float, default=1.25, help='곡률 상한 [1/m]')
    ap.add_argument('--kphys', type=float, default=1.9, help='차가 낼 수 있는 최대 곡률 [1/m]')
    ap.add_argument('--objective', choices=['short', 'mincurv'], default='short')
    ap.add_argument('--iters', type=int, default=12)
    ap.add_argument('--max-dev', type=float, default=0.8)
    ap.add_argument('--ds', type=float, default=0.1)
    a = ap.parse_args()
    try:
        yml = resolve_map(a.map)
    except Exception as e:
        ui.result_box('GLOBAL PATH RESULT', False, str(e), [('입력', a.map)],
                      ('경로 끝에 지도 이름까지: maps/real/NAME (NAME.yaml, NAME.pgm 이 그 폴더에 있어야 함)',))
        sys.exit(1)
    stem = os.path.splitext(yml)[0]
    traj = stem + '_traj.csv'
    out = stem + '_raceline.csv'
    kind = traj_kind(traj)
    opt = dict(margin=a.margin, kmax=a.kmax, out=out, ds=a.ds, objective=a.objective, iters=a.iters,
               max_dev=a.max_dev, kphys=a.kphys)
    try:
        if kind == 'mapping' and not a.from_map:
            ui.banner('GLOBAL PATH · 매핑 궤적 있음 → raceline_optimizer')
            st = a.start or tuple(float(v) for v in tl.read_traj(traj)[-1])
            tl.make(yml, *st, traj=traj, **opt)
            write_start(stem + '_start.csv', *st)
            return
        ui.banner('GLOBAL PATH · 지도만으로')
        ui.step(1, 4, f'지도 검사  {yml}')
        bad, warn, rows = check_map(yml)
        ui.table(rows)
        for w in warn:
            ui.warn(w)
        if bad:
            raise RuntimeError(' / '.join(bad))
        tm = tl.clearance_field(tl.TrackMap(yml))
        ui.step(2, 4, '출발 자세')
        if a.start:
            x0, y0, yaw0 = a.start
        else:
            x0, y0, yaw0 = pick_start_rviz(tm, a.timeout)
        ui.info(f'출발 ({x0:.3f}, {y0:.3f}, {yaw0:.3f} rad = {math.degrees(yaw0):.0f}°) · 벽거리 {float(tm.clearance([x0, y0])[0]):.2f} m')
        ui.info(f'같은 출발점으로 다시: --start {x0:.3f} {y0:.3f} {yaw0:.3f}')
        ui.step(3, 4, '지도에서 한 바퀴 고리 찾기 (출발선 막고 최단 경로)')
        P, mc = loop_from_map(tm, x0, y0, yaw0, log=ui.info)
        L = float(np.hypot(*np.diff(np.vstack([P, P[:1]]), axis=0).T).sum())
        ui.info(f'고리 {L:.2f} m · 지나간 최소 벽거리 ≥ {mc:.2f} m')
        k = min(len(P) - 1, max(1, int(0.5 / tm.res)))
        d = P[k] - np.array([x0, y0])                  # 출발점에서 고리를 따라 약 0.5 m 앞으로 가는 방향
        dev = abs(math.degrees(math.atan2(math.sin(math.atan2(d[1], d[0]) - yaw0), math.cos(math.atan2(d[1], d[0]) - yaw0))))
        if dev > 75:                                    # 곡선 위 출발점은 고리가 안쪽으로 감아 60°대도 정상
            ui.warn(f'출발 yaw 가 트랙 방향과 {dev:.0f}° 다름 → 출발 자세 확인 (png 의 초록 화살표)')
        if kind == 'mapping':
            ui.warn(f'--from-map: 매핑 궤적 {os.path.basename(traj)} 을 지도 고리로 덮어쓴다')
        write_traj(traj, P, x0, y0, yaw0)
        ui.ok(f'{os.path.basename(traj)} 저장 (localizer_node 초기 위치·drive_node 가 읽음, 마지막 줄 = 출발 자세)')
        ui.step(4, 4, 'raceline_optimizer 최적화')
        tl.make(yml, x0, y0, yaw0, traj=traj, **opt)
        write_start(stem + '_start.csv', x0, y0, yaw0)
    except KeyboardInterrupt:
        ui.fail('취소')
        sys.exit(130)
    except Exception as e:
        ui.result_box('GLOBAL PATH RESULT', False, f'{type(e).__name__}: {e}', [('지도', yml)],
                      ('출발점은 트랙 위, yaw 는 진행 방향(rad). RViz 로 고르면 --start 값이 화면에 나온다',) + tl.HINTS[2:])
        sys.exit(1)


if __name__ == '__main__':
    main()
