# LIMO PRO 실전 시험 현장 실행 매뉴얼

대상 기종: LIMO PRO (Ackermann 조향) | 운용 환경: 본체 모니터 + 키보드·마우스 (노트북 없음 · 매핑 생략)
속도 1.0 m/s · **시계방향 주행** · 맵은 시험 당일 USB로 받음

---

## 현장 필수 엄수 규칙

1. **터미널 환경 통일**: 새 터미널을 열 때마다 초기 메뉴에서 1 (Global Environment)만 선택하고, `export ROS_DOMAIN_ID=...`는 절대 입력하지 않습니다.
2. **Wi-Fi 완전 차단**: 코드 클론이 끝나면 즉시 본체 우측 상단 메뉴에서 Wi-Fi를 완전히 끕니다. 맵은 USB로 받으므로 그 뒤로 Wi-Fi는 필요 없습니다 (켜져 있으면 즉시 실격).
3. **조종기 및 조작 규정**: 조종기 왼쪽 상단 SWB 스위치를 맨 위(코드 제어 모드)로 올리고, go.py 실행(Enter) 직후 키보드·마우스에서 즉시 손을 뗍니다.
4. **명령어는 한 줄로**: 화면에서 줄바꿈되어 보이는 긴 명령어도 한 줄로 입력합니다.
5. **주행 방향은 시계방향**: 2D Pose Estimate는 항상 시계방향 진행 쪽으로 드래그합니다.

---

## 1단계. 경기 전 초기 세팅 [처음 1번만 실행]

기체를 배정받은 직후 Wi-Fi(핫스팟)를 잠깐 연결한 상태에서 첫 번째 터미널에 아래 명령어를 1회 실행합니다.

```bash
conda deactivate
cd ~/Documents
git clone https://github.com/davejun06/limo_pro_final.git
cd ~/Documents/limo_pro_final
colcon build --symlink-install
```

클론이 끝나면 **즉시 Wi-Fi를 끕니다.** 그다음 USB를 꽂고 맵 파일을 `maps/real/`로 복사합니다. (`<USB이름>`은 첫 번째 `ls`에 나온 이름)

```bash
ls /media/$USER/
cp /media/$USER/<USB이름>/* ~/Documents/limo_pro_final/maps/real/
ls ~/Documents/limo_pro_final/maps/real/
```

**[확인 및 필수 조치]** `maps/real/` 폴더 안에 시험 맵 파일(`<맵이름>.pgm`, `<맵이름>.yaml`)이 있는지 확인한 뒤 조종기 SWB 스위치를 맨 위로 올립니다. 파일 이름은 바꾸지 않습니다 (pgm 이름을 바꾸면 yaml 안의 `image:`도 고쳐야 함). 레이스라인은 2단계에서 시계방향으로 새로 만듭니다.

---

## 2단계. 터미널 실행 [터미널마다 매번 입력]

새 터미널은 창마다 환경변수가 초기화되므로, 터미널 1~5번 각각 아래 공통 블록을 먼저 입력한 뒤 각 터미널 명령을 입력합니다. (`<맵이름>`은 실제 파일명으로 변경)

```bash
conda deactivate; cd ~/Documents/limo_pro_final
export ROS_LOCALHOST_ONLY=1
source /opt/ros/humble/setup.bash
source ~/wego_ws/install/setup.bash
```

**실행 순서: 터미널 1 → 4 → 5(글로벌 패스 생성) → 2 → 3 → 5(출발).**
글로벌 패스는 RViz 클릭으로 만들므로 RViz를 먼저 켭니다. 위치추정과 주행 노드는 시작할 때 출발 자세와 레이스라인을 읽으므로 경로를 만든 뒤에 켭니다.

### [터미널 1] Ackermann 하드웨어 드라이버 실행 (계속 유지)

```bash
ros2 launch src/limo_car/limo_bringup.launch.py
```

**[확인]** 상단 라이다(YDLIDAR)가 회전하기 시작하고 빨간색 에러 없이 로그가 유지됩니다.

### [터미널 4] RViz2 실행 (계속 유지)

```bash
LIBGL_ALWAYS_SOFTWARE=1 rviz2 -d config/rviz/real.rviz
```

### [터미널 5] 시계방향 글로벌 패스 생성 (RViz 클릭)

```bash
python3 src/global_path/raceline_builder.py maps/real/<맵이름> --from-map
```

1. 터미널에 `RViz 위쪽 "2D Pose Estimate" → 출발점을 누르고 진행 방향으로 끌어서 놓기`가 뜨고, RViz에 지도가 나타납니다.
2. RViz 상단 **2D Pose Estimate** 클릭 → 출발점을 누른 채 **시계방향 진행 쪽으로 끌어서** 놓습니다.
3. `✔ SUCCESS 레이스라인 생성 완료`와 `<맵이름>_start.csv 저장`이 나오면 완료입니다. 찍은 값은 `--start X Y YAW` 형태로 화면에 나옵니다 (참고용, 다시 입력할 필요 없음).
4. 방향 확인: `xdg-open maps/real/<맵이름>_raceline.png` → 초록 화살표가 시계방향이면 됩니다. 반대로 끌었다면 같은 명령을 다시 실행해 다시 찍습니다.

> `--from-map`을 붙이면 USB에 `_traj.csv`가 들어 있어도 항상 RViz 클릭을 기다립니다. 빼면 `_traj.csv`가 있을 때 클릭 없이 그 파일의 방향대로 만들어져 시계방향이 보장되지 않습니다.
>
> 주행 방향은 레이스라인 파일의 점 순서로 정해집니다. 출발 전 RViz 2D Pose Estimate는 위치만 맞출 뿐 방향을 바꾸지 않으므로, 여기서 반드시 시계방향으로 만들어야 합니다.

### [터미널 2] 위치추정 노드(localizer_node.py) 실행 (계속 유지)

```bash
python3 src/localization/localizer_node.py --map maps/real/<맵이름>.yaml --robot limo_pro
```

**[확인]** 시작 줄에 `초기 (…) (<맵이름>_start.csv)`가 보이고, 터미널 하단에 `⌖ pose` 상태 줄이 계속 갱신됩니다. 방금 찍은 출발 자세를 초기 위치로 자동으로 읽습니다.
`--map`에는 `.yaml`을 넣습니다 (`_raceline.png`는 눈으로 확인하는 그림일 뿐).

### [터미널 3] 자율주행 대기(drive_node.py) 실행 (계속 유지)

```bash
python3 src/drive/drive_node.py --map maps/real/<맵이름>.yaml --robot limo_pro --vmax 1.0 --lite
```

**[확인]** 표에 `속도 상한 1.0 m/s`, 화면 하단에 초록색 `● READY`가 표시됩니다. 같은 이름의 `<맵이름>_raceline.csv`를 자동으로 읽습니다.

### 출발 전 위치 정렬 (터미널 4 RViz)

차를 출발점에 **시계방향 진행 쪽**으로 놓고, RViz2 상단 2D Pose Estimate 클릭 → 실제 로봇 위치에서 앞머리(라이다) 방향으로 드래그합니다. 빨간 라이다 점(`/scan`)이 지도 검은 벽선과 겹치고, 터미널 2의 `⌖ pose`에 OK와 0.7 이상 점수가 뜨면 완료입니다. RViz의 레이스라인이 차 앞쪽(시계방향)으로 이어지는지도 봅니다.

### [터미널 5] 출발 명령어 입력 대기 및 출발

```bash
python3 src/drive/go.py
```

**[출발 방법]** 위 명령어까지 미리 타이핑해 두고 대기하다가, 조교의 "출발" 구호와 동시에 Enter를 누르고 즉시 키보드·마우스에서 손을 뗍니다.

---

## 3단계. 비상(E-stop) 복구 및 경기 종료 후 정리

### 주행 중 E-stop 정지 후 재출발 (충돌 예상·5초 이상 정체)

조종기 E-stop으로 정지시킨 뒤 절대 스위치만 올려 바로 재출발하지 말고 아래 순서대로 초기화합니다. 경로는 다시 만들지 않습니다.

1. 심판이 차량 위치·방향을 바로잡아 줍니다.
2. 터미널 3(`drive_node.py`)에서 Ctrl + C로 종료 후 다시 실행해 `● READY`로 복귀시킵니다.
3. 터미널 4(RViz2)에서 2D Pose Estimate로 현재 차량 위치를 찍고 **시계방향 진행 쪽**으로 드래그해 맞춥니다.
4. 터미널 5에서 `python3 src/drive/go.py`를 다시 실행해 재출발합니다.

### 경기 종료 후 정리 (종료 후 5분 이내 필수)

1. 터미널 1~4에서 각각 Ctrl + C를 눌러 모든 실행 노드를 종료합니다.
2. 터미널 5에서 아래 명령어로 클론한 코드·맵 폴더(USB에서 복사한 맵 포함)를 완전히 삭제하고 `ls ~/Documents`로 삭제를 확인합니다.

```bash
rm -rf ~/Documents/limo_pro_final
ls ~/Documents
```
