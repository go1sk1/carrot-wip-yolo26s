# 젯슨yolop프로젝트

별칭: **yolop프로젝트**. Jetson Orin Nano Super 8GB와 comma C3X를 위한 독립 프로젝트다. 일반 카메라와 광각 카메라를 각각 YOLOP TensorRT로 처리하고, Python에서 도로·차선 복원, 차량 추적, 차선 횡단 판정, 감속 한도와 교차로 경로 보정량을 계산한다.

실제 제어 기본값은 **켜짐**이다. 끼어들기 감지와 감속의 최대 속도는 기본 50km/h이며 5~50km/h에서 5km/h 간격으로 설정한다. 카메라 보정과 차량 신호, 프레임 일치, 원본 시간의 유효성, 주행보조 활성 조건을 모두 만족해야 제어 요청이 적용된다.

## 실행 구조

1. C3X `CommaSource`: camerad VisionIPC의 일반/광각 NV12 프레임과 원본 프레임 번호·촬영 시각을 확보한다. modelV2의 주 카메라/추가 카메라 번호를 명시적으로 매핑한다.
2. `ExactSynchronizer`: 두 카메라 각각의 프레임 번호가 모델 입력과 일치하고, 카메라 간 시차가 8ms 이내인지 검사한다. 주 카메라와 모델의 촬영 시각 허용차는 최대 12ms다. 가까운 프레임으로 대체하지 않는다.
3. 인증 HTTP `/exchange`: 독립적인 7028 포트와 32바이트 공유 키를 사용한다. 수신·추론·결과 회신은 분리하고 각 대기열은 최신 항목 하나만 보관한다. 결과는 원본 모델과 세션에 묶여 있다.
4. Jetson `Pipeline`: 두 영상에 YOLOP를 실행하고 카메라별 렌즈 보정과 지면 투영을 수행한다. 자차 이동·회전을 보상해 차량을 추적한다. 차선 밖에서 접근한 이력이 있고 연속 확인된 차량만 끼어들기 후보가 된다.
5. C3X `Consumer`: 현재 모델 프레임과 결과를 다시 대조한다. 감속은 기존 가속 목표를 낮추는 방향으로만 적용한다. 운전자 조작, 비활성, CAN/보정 불량, 입력 만료에서는 기존 계획을 반환한다. 자체 CAN 송신은 하지 않는다.
6. 교차로 보정: 내비게이션의 좌·우회전 지시와 같은 방향의 방향지시등, 광각 차선의 연속성·방향·신뢰도가 필요하다. 기본 30km/h 이하, 최대 0.35m·25% 혼합의 제한된 보정이며 기존 lateral MPC가 최종 조향을 계산한다.

도로는 카메라 높이와 자세를 이용한 평면으로 근사한다. 경사·굴곡, 차선 소실, 교차로의 여러 분기와 가림에 대한 인식 정확도는 실영상으로 검증해야 한다. 예제 카메라 행렬은 설치값이 아니며 `validated:false`이므로 실제 제어에 사용할 수 없다.

## 설치와 명령

Jetson은 JetPack의 TensorRT 10.x와 CUDA 런타임을 사용한다. GPU 추론을 제외한 코드는 Python이며 Rust 코드는 아직 없다. 각 단계의 중앙값·P95·최댓값을 뷰어에서 확인한 뒤 실제 병목만 분리한다.

```sh
python3 -m pip install -e '.[jetson]'
python3 -m yolop keygen --output /secure/yolop-link.key
python3 -m yolop build-engine --onnx yolop.onnx --sha256 <verified-sha256> --output models/yolop.engine
python3 -m yolop jetson --host 127.0.0.1 --key /secure/yolop-link.key --engine models/yolop.engine --calibration config/calibration.json --config config/default.json
```

동일 키를 C3X의 권한 0600 파일에 안전하게 전달한 뒤 C3X의 openpilot 환경에서 실행한다.

```sh
python3 -m yolop comma --host 192.168.60.1 --key /data/yolop-project/link.key --config /data/yolop-project/settings.json
```

`model_main_camera`는 실제 실행 모델의 주 카메라에 맞춰 `road` 또는 `wide`로 지정한다. 자동 추정하지 않는다. `tools/prepare_openpilot_patch.py`로 사용자 Carrot 소스에 대한 검토용 패치를 생성한다. 패치는 longitudinal planner의 최종 가속 목표와 lateral MPC 입력 직전에 연결되며, 변경된 경로에 맞춰 기존 함수로 yaw·yaw rate도 다시 계산한다. 콤마가 연결되기 전에는 이 패치를 실제 기기에 적용할 수 없다.

```sh
python3 tools/prepare_openpilot_patch.py --root /path/to/carrot-checkout --output integration/openpilot.patch
python3 -B -m unittest discover -s tests -v
python3 -m yolop serve --host 127.0.0.1 --port 8792
```

## 기존 캐롯젯슨뷰어

기존 앱의 웹뷰와 8787 주소를 재사용한다. `/yolop/`는 같은 출처에서 새 프로그램 화면을 보여 준다. APK 자체를 수정하지 않는다.

설정에는 `새버전확인`, `yolo26s프로젝트로 변경`, `yolop프로젝트로 변경` 버튼이 있다. 버전 확인은 현재 선택한 프로젝트의 채널을 조회한다. 프로젝트 변경은 해당 채널의 소스와 SHA-256을 확인한 뒤 설치하고 실행 프로그램을 전환한다. 사용자 지시에 따라 관리 작업은 콤마 연결·시동 꺼짐·주행보조 해제 조건을 확인하지 않는다. 실제 기기 통신 실패는 작업 오류로 표시한다. 두 프로젝트의 설정과 설치본은 별도로 보관한다.

- YOLO26s: 기존 `jetson-updates/updates/n16-cutin/channel.json`
- YOLOP: 새 `jetson-updates/updates/yolop/channel.json`

`현재상태 저장`은 PC 도우미가 기존 `E:\CodexArtifacts\k5-paired-viewer-20261218-01a287cd\save_pair.py`를 인수 없이 실행한다. 두 기기와 PC의 기존 검증을 마친 후 활성 YOLOP 소스·엔진도 추가 보관하고 PC 사본의 해시를 검증한다. 최종 checkpoint.json은 두 기기에서 같아야 한다. 실패하면 이전 지점을 유지하거나 복원한다. PC가 켜져 있고 저장 도우미가 실행되어 있어야 실제 PC 사본을 만들 수 있다. 요청 버튼은 차량 조건과 관계없이 사용할 수 있다. 도우미의 SSH와 저장 프로세스는 Windows에서 창을 만들지 않는다.

`저장한상태 복구`는 기존 두 기기 복구 예약과 다음 부팅 적용 절차를 사용한다. 예약에 차량 상태 조건을 두지 않으며, 인증·저장 파일 검증과 동시 작업 잠금은 유지한다. 저장 당시 YOLOP가 활성 프로젝트였다면 해당 소스·엔진·프로젝트 선택도 함께 복원한다. 감속 설정과 사용자 데이터는 덮어쓰지 않는다. 일반 설치·업데이트와 프로젝트 변경은 저장 복구 지점을 바꾸지 않는다.

## 현재 검증 범위

Python 자동 시험은 합성 관측과 실제 HTTP 왕복으로 프레임·시간·세션, 양쪽 끼어들기, 속도 경계, 감속/jerk 한도, 운전자 개입, 경로 보정 한도, 프로젝트 설정과 웹 API를 확인한다. 이는 실차 검증이나 인식 정확도 평가를 대신하지 않는다. C3X가 연결되지 않은 상태에서는 실제 두 카메라 동기화, C3X 계획기 연동, 실차 감속·회전, 새로운 두 기기 저장·복구 실행을 확인할 수 없다.

YOLOP 출력 이름과 정규화는 [공식 export](https://github.com/hustvl/YOLOP/blob/main/export_onnx.py)를 따른다. TensorRT 실행은 [NVIDIA Python API](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/python-api-docs.html)를 사용한다. 공식 320×320 ONNX의 고정 리비전·해시는 업데이트 채널에 기록한다. 모델은 YOLOP 원저작자의 라이선스와 고지를 따른다.
