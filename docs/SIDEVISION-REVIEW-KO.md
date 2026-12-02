# Sidevision 검토자료 수집과 PC 제어 입력 연구

기준: ajouatom/openpilot `4e9f9869a8d187e4ff371767512745558129d288`.
별도 브랜치: `go1sk1/carrot-wip-yolo26s`의 `sidevision-review`.

이 브랜치는 YOLO26s·YOLOP 주행자료 수집을 위한 읽기 API와 **데스크톱 재생 전용** 통합 경로→제어 입력 어댑터를 추가합니다. 콤마에서 YOLO가 제동·가속·조향을 결정하도록 활성화하는 릴리스가 아닙니다. 초기 통합 후보는 다른 주행 검증에서 횡방향·속도 오차가 악화되었으며 실차 제어 승인 모델이 없습니다.

- GET `/api/sidevision/review_status`: 현재 주행 ID와 최신 구간 번호. 대기 상태에서는 이전 주행을 재사용하지 않습니다.
- GET `/api/sidevision/rlogs?route=<주행>&first=<번호>&last=<번호>`: 최대 5구간의 기록 완료 여부·원본 rlog 크기·SHA256. `.lock`이 있는 구간은 완료로 반환하지 않습니다. 로그 다운로드는 기존 `/api/dashcam/replay-source/<구간>/rlog`를 사용합니다.
- 두 API는 Params, 주행 설정, 로그 파일을 변경하지 않습니다. 파일 해시는 이벤트 루프 밖에서 계산하고 변경되지 않은 파일은 캐시합니다.
- Jetson 수집 설치 파일은 [carrot-jetson의 안내](https://github.com/go1sk1/carrot-jetson-yolo26s/blob/sidevision-review/docs/SIDEVISION-LEARNING-KO.md)를 따릅니다. 별도로 설치·시작해야 합니다.

## 제어 입력 연결 연구

`modeld`의 기본 모델 실행 뒤, 기존 `get_action_from_model()` 앞에 재생 후보를 넣는 위치를 만들었습니다. 후보는 기준 경로·프레임·카메라 시각·인식 버전을 일치시켜야 합니다. `plan` 수정과 함께 별도 `action` 출력에도 native 판단 차이를 반영합니다. 후보가 없거나 잘못되면 원래 출력 객체를 그대로 유지합니다.

`SIMULATION=1`이며 `SIDEVISION_REPLAY_DIR`가 있고 **TICI가 아닌 PC**에서만 파일 기반 재생 훅을 만듭니다. 기본 실행은 파일을 읽거나 통신하지 않습니다. 실차를 활성화하는 Params나 UI 스위치는 없습니다. 이 조건은 실차 검증을 대신하는 허가 절차가 아니라 현재 릴리스의 구현 범위를 나타냅니다.

PC 도구의 `tools.sidevision.control_replay`는 고정한 원본 Carrot 수치 함수를 사용하여 녹화자료의 후보 경로가 목표 가속도·곡률을 바꾸는지 시험합니다. 재생 결과는 실제 제동거리나 조향 안정성의 증거가 아닙니다. 인식 정답 학습과 별도로 경로·속도 정답, 독립 주행 검증, 지연·실패 복귀 검증이 필요합니다.

## 당근웹 선택

Git 도구의 **원격 저장소 추가/수정**에서 이름 `go1sk1`, URL `https://github.com/go1sk1/carrot-wip-yolo26s.git`을 등록합니다. **change branch**에서 `go1sk1/sidevision-review`를 선택합니다. 원격 별칭은 각 기기의 설정입니다. 기존 `carrot-wip`/`sidevision` 브랜치는 그대로 보존합니다.
