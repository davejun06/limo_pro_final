"""터미널 출력 모양(색·기호·요약 블록). 글로벌 패스 생성, 주행 상태 줄, 랩 표시에 공통으로 쓴다.

색은 터미널(tty)일 때만 켠다. 끄기: NO_COLOR=1, 강제로 켜기: RACE_COLOR=1.
"""
import io
import os
import sys
import unicodedata


def _color_on():
    """출력을 가로채 문자열로 받는 중(redirect_stdout)이면 색을 넣지 않는다(서비스 응답 등에 섞이지 않게)."""
    if isinstance(sys.stdout, io.StringIO) or os.environ.get('NO_COLOR'):
        return False
    return os.environ.get('RACE_COLOR') == '1' or sys.stdout.isatty()

_CODES = dict(red='31', green='32', yellow='33', blue='34', magenta='35', cyan='36', gray='90',
              bold='1', dim='2')
WIDTH = 60


def c(text, *styles):
    if not styles or not _color_on():
        return str(text)
    return '\033[' + ';'.join(_CODES[s] for s in styles) + 'm' + str(text) + '\033[0m'


def _w(s):
    """화면 폭(한글 등 넓은 글자 = 2칸)."""
    return sum(2 if unicodedata.east_asian_width(ch) in 'WF' else 1 for ch in s)


def _pad(s, n):
    return s + ' ' * max(0, n - _w(s))


def out(line=''):
    print(line, flush=True)


def banner(title, color='cyan'):
    t = f' {title} '
    side = max(2, (WIDTH - _w(t)) // 2)
    out(c('━' * side + t + '━' * (WIDTH - side - _w(t)), color, 'bold'))


def rule(color='cyan'):
    out(c('━' * WIDTH, color, 'bold'))


def step(n, total, msg):
    out(f' {c(f"[{n}/{total}]", "blue", "bold")} {msg}')


def info(msg):
    out(f'   {c("·", "gray")} {msg}')


def ok(msg):
    out(f' {c("✔", "green", "bold")} {msg}')


def warn(msg):
    out(f' {c("⚠", "yellow", "bold")} {c(msg, "yellow")}')


def fail(msg):
    out(f' {c("✘", "red", "bold")} {c(msg, "red", "bold")}')


def table(rows, label_w=14):
    """rows = [(라벨, 값), ...] → 라벨 열을 맞춰 출력."""
    for k, v in rows:
        out(f'   {c(_pad(k, label_w), "gray")} {v}')


def result_box(title, success, headline, rows, hints=()):
    """성공/실패 요약 블록."""
    color = 'green' if success else 'red'
    banner(title, color)
    (ok if success else fail)(('SUCCESS  ' if success else 'FAILED   ') + headline)
    if rows:
        table(rows)
    for h in hints:
        out(f'   {c("→", "yellow")} {h}')
    rule(color)


# ---------- 주행 화면 ----------
def _grade(x, bad, warn_, low_is_bad=True, fmt='{:.2f}'):
    s = fmt.format(x)
    if low_is_bad:
        return c(s, 'red', 'bold') if x < bad else c(s, 'yellow') if x < warn_ else c(s, 'green')
    return c(s, 'red', 'bold') if x > bad else c(s, 'yellow') if x > warn_ else s


def drive_status(t, lap, s, v_meas, v_cmd, off, clr, nobs, blocked, tight, reached, plan_ms):
    """주행 중 0.5 s마다 찍는 상태 한 줄."""
    sep = c('│', 'gray')
    flags = ''
    if blocked:
        flags += ' ' + c('■ BLOCK', 'red', 'bold')
    if tight:
        flags += ' ' + c('▲ TIGHT', 'yellow', 'bold')
    k = '-' if reached is None else str(reached)
    return (f'{c("▸", "cyan")} {t:6.1f}s {sep} L{lap} {sep} {s:5.1f}m {sep} '
            f'v {v_meas:4.2f}{c("/", "gray")}{v_cmd:4.2f} {sep} off {off:+.2f} {sep} '
            f'clr {_grade(clr, 0.165, 0.25)} {sep} obs {nobs:>4} {sep} k{k:>2} {sep} '
            f'plan {_grade(plan_ms, 300, 150, low_is_bad=False, fmt="{:3.0f}")}ms{flags}')


def lap_line(n, t, best, prev=None):
    """랩 완주 표시."""
    mark = c(' ★ BEST', 'magenta', 'bold') if best is not None and t <= best + 1e-9 else ''
    diff = ''
    if prev is not None:
        d = t - prev
        diff = '  ' + c(f'{d:+.2f}s', 'green' if d < 0 else 'yellow')
    best_s = f'  best {best:.2f}s' if best is not None else ''
    return c(f'◆ LAP {n:>2}  {t:6.2f}s', 'green', 'bold') + diff + c(best_s, 'gray') + mark


def ready(cmd):
    rule('green')
    out(f' {c("● READY", "green", "bold")}  출발 명령:  {c(cmd, "bold")}')
    rule('green')


# ---------- 노드 이름·이벤트 ----------
_TAG_COLOR = dict(AVOID='magenta', ESCAPE='yellow', LOC='cyan', MAP='blue', PATH='blue', DRIVE='green', SYS='gray')


def node(name, msg):
    """노드 이름을 붙인 한 줄:  ◈ localizer │ 메시지"""
    out(f'{c("◈ " + name, "blue", "bold")} {c("│", "gray")} {msg}')


def event(tag, msg, level='info'):
    """주행 중 사건 한 줄:  ◇ [AVOID] 메시지 / ⚠ [ESCAPE] 메시지"""
    col = {'info': _TAG_COLOR.get(tag, 'cyan'), 'warn': 'yellow', 'error': 'red'}[level]
    sym = {'info': '◇', 'warn': '⚠', 'error': '✘'}[level]
    body = msg if level == 'info' else c(msg, col)
    out(f' {c(sym, col, "bold")} {c(f"[{tag}]", col, "bold")} {body}')


def loc_status(est, spread, score, nupd, proc_ms, extra=''):
    """localizer 2 s마다 상태:  ⌖ pose (x, y, θ) │ 퍼짐 │ 점수 │ 갱신 │ 처리 [│ extra]"""
    import math
    sep = c('│', 'gray')
    return (f'{c("⌖", "cyan", "bold")} pose ({est[0]:6.2f}, {est[1]:6.2f}, {math.degrees(est[2]):4.0f}°) {sep} '
            f'퍼짐 {_grade(spread, 0.30, 0.10, low_is_bad=False, fmt="{:.3f}")} m {sep} '
            f'점수 {_grade(score, 0.5, 0.7)} {sep} 갱신 {nupd:>5} {sep} {proc_ms:4.1f} ms'
            + (f' {sep} {extra}' if extra else ''))


def map_status(n_kf, n_scan, n_drop, pose):
    """매핑 5 s마다 상태:  ✚ 키프레임 │ 스캔(버림) │ pose"""
    sep = c('│', 'gray')
    p = f'({pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f})' if pose else c('없음(TF 대기)', 'yellow')
    drop = c(str(n_drop), 'yellow') if n_drop else '0'
    return f'{c("✚", "blue", "bold")} 키프레임 {n_kf:>4} {sep} 스캔 {n_scan:>5} (버림 {drop}) {sep} pose {p}'
