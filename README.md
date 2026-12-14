# limo_pro_real — LIMO Pro 실차 실행용

**로봇 본체에서 python3 로 실행한다.** 본체에 필요한 ROS 패키지(limo_msgs, ackermann_msgs, tf2_ros)와 numpy·scipy가 있으면 된다. scikit-image 는 없어도 된다

## 구성
| 경로 | 내용 |
|---|---|
| `src/limo_car/` | **로봇 연결**: `limo_bringup.launch.py`(로봇 호스트 드라이버: URDF, limo_ackerman_base, ydlidar, EKF), `vehicle_spec.py`·`sensor_hub.py`(프로파일·명령 발행·센서 공용), `speed_tuner.py`·`steer_tuner.py`(보정), `rviz_bridge.py`(노트북 RViz 중계) |
| `src/mapping/` | **매핑**: `mapper_node.py`(ROS 노드) + `pose_graph_slam.py`(핵심) — 스캔매칭 + 포즈 그래프(루프 닫힘) + 동적 물체 제거 |
| `src/global_path/` | **global path**: `raceline_builder.py`(실행 명령: 지도 경로 하나 → 레이스라인, 매핑 궤적이 없으면 지도에서 한 바퀴 고리를 찾아 `_traj.csv` 도 만듦) + `raceline_optimizer.py`(매핑 궤적 → 중앙선 → '곡률 상한 아래 최단') |
| `src/localization/` | **위치추정**: `localizer_node.py`(ROS 노드) + `scan_match_filter.py`(핵심) — 스캔매칭 + 칼만 + odom 배율 추정 |
| `src/local_path/` | **local path**: `corridor_planner.py`(통로 계획 + 장애물 인식, `escape_planner.py`(막힘 탈출 경로) |
| `src/control/` | **경로 추종 제어**: `path_tracker.py`(지연 보상 + 곡률 피드포워드 + LQR) |
| `src/drive/` | **주행**: `drive_node.py`(local path + control 을 묶어 차를 움직이는 노드), `go.py`(출발 신호) |
| `src/common/` | 공용: `terminal_view.py`(터미널 출력 모양), `map_grid.py`(지도 읽기·곡률 함수) |
| `config/robots/limo_pro.yaml`, `calib_pro_1118.yaml`, `config/rviz/real.rviz` | 로봇 프로파일, 보정, RViz |
| `test/` | 노트북 오프라인 시험(locsim 위치추정, mapsim 매핑, plansim 계획·제어) |

## 실행 순서 (로봇 본체, python3)
2026-12-09 LIMO Pro 실차에서 이 순서로 매핑 → global path → 위치추정 → 주행 1랩 완주(vmax 0.3).
```bash
# 처음 한 번
git clone https://github.com/davejun06/limo_pro_real.git ~/Documents/limo_pro_real
# 터미널마다 먼저
cd ~/Documents/limo_pro_real
export ROS_LOCALHOST_ONLY=1; source /opt/ros/humble/setup.bash; source ~/wego_ws/install/setup.bash

ros2 launch src/limo_car/limo_bringup.launch.py                               # 1. 드라이버(계속 켜 둠)
python3 src/mapping/mapper_node.py maps/real/NAME --robot limo_pro        # 2. 매핑: 한 바퀴 + 출발점 1~2 m 지나 세움 → Ctrl+C = maps/real/NAME.* 저장
                                                                            #    (받은 지도면 2 대신 NAME.pgm·NAME.yaml 을 maps/real/ 에 넣는다)
python3 src/global_path/raceline_builder.py maps/real/NAME                          # 3. global path → NAME_raceline.csv(+ .png)
                                                                            #    받은 지도: 출발 자세 = --start X Y YAW 또는 RViz 2D Pose Estimate 클릭
python3 src/localization/localizer_node.py --map maps/real/NAME.yaml --robot limo_pro    # 4. 위치추정(3 의 출발 자세 = NAME_start.csv 에 차를 놓고 시작, 매퍼는 끈 상태)
python3 src/drive/drive_node.py --map maps/real/NAME.yaml --robot limo_pro --vmax 0.3 --lite   # 5. 주행 노드 → READY
python3 src/drive/go.py                                                  # 6. 출발. 정지 = 5 의 창에서 Ctrl+C
python3 src/limo_car/rviz_bridge.py                                           # (선택) 노트북 RViz 중계
```
- 로봇 RViz: `rviz2 -d config/rviz/real.rviz` (SSH 창이면 `export DISPLAY=:0` 먼저). 노트북 RViz: `ROS_LOCALHOST_ONLY=0 ROS_DOMAIN_ID=42 rviz2 -d config/rviz/real.rviz`
- 매핑 중에도 graph_mapper 가 /map(1 Hz)·지나온 길·차 위치·TF map→odom 을 내서 RViz 에 보인다(`--no-viz` 로 끔).
- `maps/` 는 git 에 올라가지 않는다. 지도는 따로 백업.

### 받은 지도(조교 제공 등, pgm/yaml 만)로 global path
```bash
python3 src/global_path/raceline_builder.py maps/real/NAME --start X Y YAW     # 출발 자세를 숫자로 [m, m, rad]
python3 src/global_path/raceline_builder.py maps/real/NAME                     # 출발 자세를 RViz 에서 클릭
```
- RViz 클릭: global_path 와 **같은 컴퓨터·같은 ROS 설정**의 RViz 에서 Fixed Frame `map`, Map 표시(`/map`, Durability Transient Local) →
  위쪽 `2D Pose Estimate` 로 출발점을 누르고 진행 방향으로 끌기. 고른 값은 `--start ...` 로 화면에 찍힌다(다음부터 그대로 사용).
- 하는 일: 지도 검사(smloc 이 읽는 P5 pgm 인지, negate, origin yaw, 회색 칸) → 트랙 안쪽 벽을 찾아 출발선(안쪽 벽 → 출발점 → 바깥)을 막고
  벽에서 먼 칸으로 한 바퀴 최단 경로 → `NAME_traj.csv`(첫 줄 `global_path` 표시, 마지막 줄 = 출발 자세) → raceline_optimizer 최적화.
  후보·선택한 안쪽 벽이 화면에 나오고, `NAME_raceline.png`(파랑 = 고리, 빨강 = 결과, 초록 = 출발)로 확인한다.
- 출발 자세는 `NAME_start.csv` 에 저장되고 localizer_node.py 가 초기 위치로 읽는다 → 레이스라인 0번 점과 위치추정 시작점이 자동으로 같다.
  smloc 우선순위: `--init` → `NAME_start.csv`(단 `_traj.csv` 보다 새것일 때. 다시 매핑했으면 경고 후 궤적 마지막 줄) → 궤적 마지막 줄.
- 우리가 매핑한 지도(`NAME_traj.csv` 가 mapper_node 것)는 raceline_optimizer 와 똑같이 처리한다(`--start` 를 줘도 궤적은 그대로). `--from-map` 이면 궤적을 무시하고 지도에서 찾는다.
- 오프라인 확인(2026-12-09, 궤적 마지막 줄을 출발 자세로): 궤적 사용 vs 지도만 — track1 11.49/11.53 m, t1125b 11.66/11.65 m,
  t1125 11.75/11.75 m, duct(시뮬) 45.63/45.63 m. 실차 주행은 미검증.


