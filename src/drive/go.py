#!/usr/bin/env python3
"""
  python3 src/drive/go.py
"""
import os
import time
if os.environ.get('RACE_REAL') != '1':     
    os.environ['ROS_LOCALHOST_ONLY'] = '1'
import rclpy  # noqa: E402
from std_msgs.msg import Empty  # noqa: E402

rclpy.init()
n = rclpy.create_node('race_go')
pub = n.create_publisher(Empty, '/race/go', 10)
t0 = time.time()
while pub.get_subscription_count() == 0 and time.time() - t0 < 5.0:   
    rclpy.spin_once(n, timeout_sec=0.01)
if pub.get_subscription_count() == 0:
    print('드라이버(drive_node.py)가 실행 중이 아님 - READY 확인 후 다시 실행')
else:
    t1 = time.time()                    
    while time.time() - t1 < 0.3:
        pub.publish(Empty())
        rclpy.spin_once(n, timeout_sec=0.03)
    print('go')
n.destroy_node()
rclpy.shutdown()
