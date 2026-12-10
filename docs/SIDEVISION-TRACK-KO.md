# CD210 + YOLO26s·YOLOP 트랙 연구 모드

이 브랜치는 YOLO 보정을 실제 횡·종 제어 소비 지점에 연결한다. CD210의 원래 경로와 action은 유지하고,
`modelV2.sidevisionTrack`에 별도 요청을 기록한다. 조향은 `controlsd`의 차선/레인리스 선택 뒤, 기존 곡률 제한 전에
가산한다. 감속은 `LongitudinalPlanner`의 ACC/주행모델 모드 선택과 코스팅·신호 보조 처리 뒤 최종 `aTarget`에 반영한다.
기존 제어 활성 조건, 운전자 감시, 차량 제어기 및 Panda 제한은 그대로 적용된다.

차종·콤마 기종 화이트리스트는 없다. K5 2024/C3X/Orin Nano 8GB를 첫 시험 환경으로 삼으며 EV9/C4·아이오닉6도
같은 경로를 사용한다. 실제 카메라 센서의 내부 파라미터와 보정값을 적용한다. 현재 알려진 센서는 AR0231,
OX03C10, OS04C10이다. 알 수 없는 센서나 원본 센서의 종횡비와 맞지 않는 영상에서는 보정을 해제한다.
같은 종횡비로 자른 영상을 자동 판별하지는 않으므로, 브리지는 기존 원본 road 스트림의 화각을 그대로 사용해야 한다.
종방향 개입은 기존 openpilot 종방향 제어가 활성화된 차량에서 적용된다. 순정 ACC만 사용하는 구성에 제동 명령을 새로 만들지 않는다.

## 이번 구현의 동작 범위

- **끼어들기:** YOLO 차량 상자를 동일 프레임의 콤마 카메라·모델·보정값에 연결한다. 도로 마스크와 접지점의 지면 투영,
  동일 객체의 연속 3프레임 이상 안쪽 이동을 확인해 예비 감속을 요청한다. 최대 목표는 −0.5 m/s²이며 추가 감속의
  변화율은 0.5 m/s³ 이하다. 기존 모델/레이더가 더 강하게 제동하면 그 제동을 유지한다.
- **회전:** 기본 모델이 이미 회전 중일 때만 YOLOP의 양쪽 차선과 도로 내부를 연속 확인해 경로 중심 보정을 요청한다.
  경로 선택이나 회전 시작·자동 차선 변경은 하지 않는다. 보정은 기본 곡률 크기의 25%, 0.002/m,
  추가 횡가속도 0.15 m/s² 중 가장 작은 한계 안에 둔다. 추가 횡가속도 변화율은 0.3 m/s³ 이하다.
  회전 곡률에 따라 감속 상한도 요청할 수 있다.
- **가속:** YOLO는 가속 상한을 낮추고 해제할 수 있다. 추가 양의 가속이나 자동 출발은 요청하지 않으며 정상 가속은
  기존 주행모델·플래너가 결정한다.
- **시험 세션:** 별도의 최저 속도·최고 속도 제한이나 기본 만료 타이머를 두지 않는다. 정지 상태도 처리하며, 운전자 페달·핸들 개입, 주행보조 해제,
  보정/메시지 불량, 프레임 200 ms 초과, USB 단절 또는 세션 종료 시 YOLO 보정이 해제되고 기본 정책이 계속 동작한다.
  세션은 정차·주행보조 해제 상태에서 시작하고 수동 종료까지 이어진다. USB 연결 상실 후에는 다시 시작해야 하며, 재부팅하면 세션은 사라진다.
  세션 시간은 녹화 시간과 별개다. 기본 차량 제어 조건과 속도에 따른 보정량 제한이 함께 적용된다.

이는 수치·소프트웨어 제한을 둔 연구 구현이다. 단안 지면 투영은 거리 정답이 아니며 경사·가림·차선 오인식은 남아 있다.
설정된 한계의 차량 물리 검증, 실제 폐루프 조향·제동, 종합 객체인식 정확도는 별도 트랙 시험 대상이다.

## 설치 및 활성화

기존 캐롯젯슨뷰어 사용자는 **콤마 당근웹 Git Pull → 뷰어 설정의 앱 업데이트 → 트랙 주행 보조** 순서로 적용한다.
뷰어 2026.12.10.3부터 `콤마 연결`, `트랙 보조 시작`, `트랙 보조 종료` 버튼으로 페어링과 세션을 처리한다.
페어링 키는 기기 사이에서 교환하며 화면에 표시하지 않는다. 콤마 연결은 PC에 연결된 Offroad 상태에서도 가능하다.
실제 보조 시작에는 시동이 켜진 상태의 신선한 차량 신호와 정차·주행보조 해제가 필요하다.
업데이트·observer 재시작 시 기존 세션을 해제하고 사용자에게 새 시작을 요구한다. 설치만으로 자동 주행보조 진입이나 시험 시작이 이루어지지 않는다.
뷰어가 이 버전이면 아래 수동 파일 복사 절차는 필요 없다. 모델·cooperative 스케줄 준비 조건과 시험 범위는 동일하다.

콤마에는 이 브랜치의 전체 소스와 갱신된 cereal 바인딩이 필요하다. 정차 후 주행보조를 해제한 상태에서 소스를 적용하고
기존 프로젝트의 빌드·재시작 절차를 수행한다. `log.capnp`만 바꾸고 이전 바이너리를 그대로 사용하지 않는다.
아래 콤마 명령의 작업 디렉터리는 `/data/openpilot`이다. Jetson에는 기존 CD210 native 호스트,
서명된 Sidevision 앱 업데이트 관리자, YOLO26s·YOLOP 엔진과 검증된 cooperative 설정이 먼저 설치되어 있어야 한다.
이 도구는 모델을 내려받거나 CD210 서비스·GPU 우선순위를 변경하지 않는다.

1. 이 저장소의 `tools/sidevision_track/jetson.py`를 Jetson의 지속 저장소에 복사한다. Jetson에서 설치된 모델 식별값을 저장한다.

   ```bash
   ROOT=/run/carrot-data/sidevision-learning
   "$ROOT/venv/bin/python" /path/to/jetson.py identity --root "$ROOT" > /tmp/track-identities.json
   ```

2. `track-identities.json`을 콤마 `/data/sidevision-track/identities.json`에 복사한다. 콤마의 시동을 켜서
   `carState`가 발행되는 상태에서 정차·주행보조 해제를 확인한 뒤 실행한다.

   ```bash
   cd /data/openpilot
   python tools/sidevision_track/session.py configure --identities /data/sidevision-track/identities.json
   ```

   `/data/sidevision-track/track-bridge.json`에 생성된 페어링 키는 출력하지 않는다. 이 파일을 Jetson의
   `$ROOT/track-bridge.json`으로 비공개 복사한다. 저장소·리뷰 자료·채팅에 넣지 않는다.

3. 두 장치를 offroad 상태로 둔 뒤 Jetson에서 일반 observer를 이 부팅에 한해 트랙 연결 실행기로 바꾼다.

   ```bash
   sudo "$ROOT/venv/bin/python" /path/to/jetson.py install --root "$ROOT" --config "$ROOT/track-bridge.json"
   ```

   원래 서비스 파일과 서명된 앱 소스는 유지한다. `/run/systemd/system`의 observer override만 추가한다.
   같은 resident inference worker와 CD210 우선 cooperative 스케줄, 기존 Wi-Fi 뷰어와 연구 기록을 사용한다.
   Jetson을 재부팅하면 원래 observer가 실행된다. 주행 중 서비스 설치·제거는 거부한다.

4. 통행을 차단한 트랙에서 시동을 켜고, 정차·주행보조 해제 상태의 콤마에서 시험 세션을 시작한다.

   ```bash
   python tools/sidevision_track/session.py arm
   python tools/sidevision_track/session.py status
   ```

   이후 기존 방식으로 주행보조를 켠다. 이 명령은 주행보조를 자동으로 켜지 않는다. 세션과 새 인식 프레임이 모두 있어야
   보정이 적용된다. 인식 앱/엔진/프로파일을 변경하면 식별값을 다시 등록하고 새 세션을 시작한다.

## 확인과 종료

`GET /api/sidevision/track/status`는 세션과 입력 프레임 나이를 보여준다. 이것만으로 실제 보정 적용을 판단하지 않는다.
실제 요청은 rlog의 `modelV2.sidevisionTrack`에서 확인하고, 조향은 `controlsState.desiredCurvature`, 감속은
`longitudinalPlan.aTarget` 및 `carControl.actuators`와 함께 비교한다. 활성/해제 시점, 원래 CD210 action,
source frame/time, reason을 함께 보존한다. 소프트웨어 테스트 통과는 실차 주행 검증을 뜻하지 않는다.

### 전체 시험 기록과 재생

뷰어 2026.12.10.4의 전체 기록 모드는 인식 결과가 생성된 모든 프레임의 JPEG, 원본·필터링된 객체,
객체 ID·확률, 도로·차선 마스크, 인식 특성, 처리 시간과 누락 횟수를 저장한다. 같은 프레임의 CD210 경로·가감속,
보정값·운전자 입력 및 시간 표시가 있는 제어 출력 스냅샷도 함께 남긴다. 끼어들기 관찰, 커브 주행,
모델 경로와 YOLOP 도로 영역의 차이, 가속·감속 요청 차이를 검토 태그로 기록한다. 태그는 정답이나 오류 확정이 아니다.

원본 rlog는 닫힌 구간마다 회수하고 주행·구간별 한 번 저장한다. 고주기 제어 명령·상태의 전체 시간 순서는 이 원본을 따른다.
프레임에 첨부된 최신 제어 스냅샷은 자신의 발행 시간·유효성을 보존하며 카메라와 동일 시각이라고 간주하지 않는다.
페어링·시작·종료 및 프레임 전송 응답은 세션의 `track-events.jsonl`에 기록하며 페어링 키는 기록하지 않는다.

전체 기록 ZIP은 Jetson의 `/run/carrot-data/sidevision-learning/candidates`, 원본 rlog ZIP은 그 아래 `rlogs`,
세션 기록은 `sessions/<실행 ID>`에 보존한다. 전체 기록은 USB 복사 후에도 로컬 원본을 자동 삭제하지 않는다.
기록용 여유 공간이 부족하거나 저장이 지연되면 누락 수·오류를 뷰어에 표시하고 기존 자료를 보존한다.
이는 생성된 추론 결과의 전체 기록이며, GPU 양보·영상 누락으로 추론하지 못한 프레임 수는 별도 카운터로 남긴다.

뷰어 설정의 `저장된 주행 영상·YOLO·모델 경로 비교 재생`을 열면 기록된 영상·객체·마스크와 파란색 CD210 경로를
함께 볼 수 있다. 재생은 읽기 전용이며 실제 차량 제어를 시작하지 않는다. 과거 관찰 자료는 당시의 보정 효과를 증명하지 않는다.

콤마에서 `python tools/sidevision_track/session.py disarm`을 실행하면 즉시 세션을 제거한다.
`disable`은 다음 세션의 활성화도 막는다. 다시 사용하려면 `configure`로 페어링을 갱신한다.
Jetson observer를 원래대로 복원하려면 offroad에서 다음 명령을 실행하거나 Jetson을 재부팅한다.

```bash
sudo "$ROOT/venv/bin/python" /path/to/jetson.py remove --root "$ROOT"
```

로컬 계약·연결 테스트: `python -m pytest -c /dev/null --noconftest --rootdir=. -q tools/sidevision_track`.
이 테스트는 실제 cereal 직렬화, 원본 메시지 불변성, 소비 지점, 프레임·세션·운전자 취소를 검사하며 CAN을 보내지 않는다.
