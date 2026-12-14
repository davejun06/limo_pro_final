#!/usr/bin/env python3
"""로봇 안 토픽을 Wi-Fi 도메인으로 중계해 노트북 RViz 로 볼 때 사용"""
import argparse
import importlib
import os
import struct
import subprocess
import sys
import time

# 토픽, 메시지 타입("패키지.msg/이름"), latched(transient_local) 여부
RELAYED = (
    ('/tf', 'tf2_msgs.msg/TFMessage', False),
    ('/tf_static', 'tf2_msgs.msg/TFMessage', True),
    ('/scan', 'sensor_msgs.msg/LaserScan', False),
    ('/map', 'nav_msgs.msg/OccupancyGrid', True),
    ('/race/raceline', 'nav_msgs.msg/Path', True),
    ('/race/local_path', 'nav_msgs.msg/Path', False),
    ('/pf/pose', 'geometry_msgs.msg/PoseWithCovarianceStamped', False),
    ('/mapping/trajectory', 'nav_msgs.msg/Path', False),
    ('/race/car_pose', 'geometry_msgs.msg/PoseStamped', False),
)
FRAME = struct.Struct('<BI')            # (토픽 번호, 바이트 길이) 머리말
REPORT_EVERY = 5.0                      # 전달 개수 출력 주기 s


def load_type(spec):
    mod, name = spec.split('/')
    return getattr(importlib.import_module(mod), name)


def make_qos(latched, best_effort=False):
    """latched → transient_local + reliable(늦게 붙은 RViz 도 지도를 받음).
    best_effort → 구독 쪽은 어떤 발행자와도 맞고(LiDAR 드라이버는 best effort), 발행 쪽은 Wi-Fi 재전송을 안 함."""
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    if latched:
        return QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                          durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    return QoSProfile(depth=5, history=HistoryPolicy.KEEP_LAST,
                      reliability=ReliabilityPolicy.BEST_EFFORT if best_effort else ReliabilityPolicy.RELIABLE)


# ---------------------------------------------------------------- 자식: Wi-Fi 쪽 발행
def publish_side():
    import rclpy
    from rclpy.serialization import deserialize_message
    rclpy.init()
    node = rclpy.create_node('viz_relay_out')
    types = [load_type(spec) for _, spec, _ in RELAYED]
    pubs = [node.create_publisher(ty, topic, make_qos(latched, topic == '/scan'))
            for ty, (topic, _, latched) in zip(types, RELAYED)]
    pipe = sys.stdin.buffer
    while True:
        head = pipe.read(FRAME.size)
        if len(head) < FRAME.size:              # 부모가 끝남
            return
        idx, size = FRAME.unpack(head)
        body = pipe.read(size)
        try:
            pubs[idx].publish(deserialize_message(body, types[idx]))
        except Exception as e:  # noqa: BLE001  (한 메시지 실패로 중계 전체를 멈추지 않음)
            print(f'[relay] {RELAYED[idx][0]} 발행 실패: {e}', file=sys.stderr, flush=True)


# ---------------------------------------------------------------- 부모: 로봇 안 구독
class Forwarder:
    def __init__(self, child, scan_hz):
        self.child = child
        self.scan_gap = 1.0 / scan_hz if scan_hz > 0 else 0.0
        self.last_scan = 0.0
        self.static_tf = {}                     # child_frame_id → 변환 (여러 발행자의 tf_static 을 합침)
        self.count = [0] * len(RELAYED)

    def callback(self, idx):
        from rclpy.serialization import serialize_message
        topic = RELAYED[idx][0]

        def on_msg(m):
            if topic == '/scan':
                now = time.monotonic()
                if now - self.last_scan < self.scan_gap:
                    return
                self.last_scan = now
            elif topic == '/tf_static':
                # latched depth 1 이라 마지막 메시지만 남으므로, 지금까지 본 정적 변환을 모두 담아 보낸다
                for tf in m.transforms:
                    self.static_tf[tf.child_frame_id] = tf
                m.transforms = list(self.static_tf.values())
            data = serialize_message(m)
            try:
                self.child.stdin.write(FRAME.pack(idx, len(data)) + data)
                self.child.stdin.flush()
            except BrokenPipeError:
                raise SystemExit('[relay] 송신 프로세스 종료')
            self.count[idx] += 1
        return on_msg

    def summary(self):
        return '  ' + ' '.join(f'{topic}={n}' for (topic, _, _), n in zip(RELAYED, self.count))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--domain', type=int, default=42)
    ap.add_argument('--scan-hz', type=float, default=5.0)
    ap.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        publish_side()
        return

    here = os.environ.get('ROS_DOMAIN_ID', '0')
    if str(a.domain) == here:
        raise SystemExit(f'[relay] --domain {a.domain} 이 지금 도메인과 같다 → 다른 번호를 줄 것')
    out_env = dict(os.environ, ROS_LOCALHOST_ONLY='0', ROS_DOMAIN_ID=str(a.domain))
    out_env.pop('FASTRTPS_DEFAULT_PROFILES_FILE', None)        # 로컬 전용 전송 설정을 빼야 Wi-Fi 로 나간다
    child = subprocess.Popen([sys.executable, os.path.abspath(__file__), '--child'],
                             stdin=subprocess.PIPE, env=out_env)

    import rclpy
    rclpy.init()
    node = rclpy.create_node('viz_relay_in')
    fwd = Forwarder(child, a.scan_hz)
    for i, (topic, spec, latched) in enumerate(RELAYED):
        node.create_subscription(load_type(spec), topic, fwd.callback(i), make_qos(latched, True))
    print(f'[relay] 도메인 {here}(로봇 안) → 도메인 {a.domain}(Wi-Fi). 노트북: '
          f'ROS_LOCALHOST_ONLY=0 ROS_DOMAIN_ID={a.domain} rviz2 -d config/rviz/real.rviz', flush=True)
    next_report = time.monotonic() + REPORT_EVERY
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            if time.monotonic() >= next_report:
                next_report += REPORT_EVERY
                print(fwd.summary(), flush=True)
    except KeyboardInterrupt:
        pass
    except Exception as e:  # noqa: BLE001
        print(f'[relay] 중단: {e}', file=sys.stderr, flush=True)
    finally:
        child.terminate()


if __name__ == '__main__':
    main()
