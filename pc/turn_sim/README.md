# K5 교차로 시뮬레이터 1.0.0

[Windows 64비트 실행 파일](https://github.com/go1sk1/carrot-wip-yolo26s/releases/download/k5-metadrive-pc-v1.0.0/K5-MetaDrive-1.0.0-win64.zip)을 쓰기 가능한 폴더에 모두 풀고 **K5MetaDrive.exe**를 실행한다. OpenGL을 지원하는 그래픽 드라이버가 필요하다. 첫 시험에서 지도와 그래픽을 초기화하는 시간이 걸린다. 재생은 결과로 저장한 HTML을 Edge 또는 Chrome에서 연다. 실행 파일을 단독으로 옮기지 않는다.

## 자동학습 결과로 시험하기

1. **최신본**을 누르면 TurnLab의 자동수집 설정에서 저장소를 읽고 학습상태.json의 마지막 완료 폴더를 찾는다. 기본 학습기 위치는 E:\K5-TurnLab이다. **폴더 선택**으로 다른 학습기 폴더, 자동수집 저장소 또는 summary.json이 있는 개별 자동학습 결과 폴더를 지정할 수도 있다.
2. 콤마와 비교할 자동학습 모델 하나를 고른다. 기본 선택은 AI 분석이 지정한 **AI 개선 후보**다. **기존 학습본**을 선택하면 같은 회차의 첫 학습 결과에서 결합 모델을 우선 사용한다. 후보를 고르더라도 TurnLab의 판정이나 기준 파일은 바뀌지 않는다. 후보가 없는 회차는 기존 학습본으로 시작한다. 각 시험에서 선택한 한 파일과 콤마 ONNX의 무결성을 검사한다.
3. 좌회전, 우회전 또는 양방향과 목표 속도 12·15·18·20·24 km/h를 선택한다. 처음에는 양방향 18 km/h로 시작한다. 한 방향에서 같은 장면과 두 모델의 독립 주행을 차례로 계산한다. **같은 장면만 비교**를 고르면 첫 시험만 한다. 시험 시간을 줄이려면 한 방향부터 선택한다.
4. **비교 시작**을 누른다. 완료되면 자동으로 재생 화면을 연다. **모델별 주행**에서 차량별 광각 영상을 바꾸거나 **진입 시점**, **처음**, **재생**, 슬라이더와 배속을 사용한다. 가상차가 일찍 종료되면 마지막 위치에 멈춘다. 키보드로는 재생 화면의 여백을 클릭하고 스페이스바 또는 좌우 화살표를 누른다.
5. **최근 결과**에서 다시 볼 수 있다. 실행 폴더의 시뮬레이션결과 아래에 시간별로 시뮬레이션.html, 비교.csv, summary.json이 생긴다. 개인 모델과 녹화 원본은 배포물에 포함하지 않는다. 결과 HTML에는 예측과 가상 영상이 포함된다. 재생에는 학습기나 네트워크가 필요 없다.

## 수치 해석

- **같은 장면 예측**은 중심선을 따라가는 기준 차량을 한 번 운행하며 두 모델에 시간상 대응하는 입력을 준다. 교차로 5 m 전부터 회전 연결로 끝까지, 3초 이후 위치까지 기록된 공통 시점에서만 평가한다. 각 시점에 모델이 예상한 1·2·3초 뒤의 평면 위치와 가상차가 도달한 위치 사이의 거리를 평균한다. 속도 오차도 포함한다.
- **모델별 주행**은 같은 초기 상태로 다시 시작한다. **교차로 2 m 전** 또는 기준 차량이 **20° 회전 후**에 도달한 시점부터 각 모델의 1초 뒤 예상 위치를 같은 순수 추종 방식으로 따라간다. 모델에 정답 경로를 넣지 않는다. 시작 시점까지 차량 위치와 방향의 일치를 검사한다. 이후에는 각자 다른 카메라와 차량 이력을 갖는다. 감기·풀기 예측은 표시용이다.
- 중심선 거리는 가상차 기준점에서 목표 차로 중심선까지의 최단거리다. 가상차의 폭은 빼지 않는다. 진출부 10 m에서 목표 방향 차이 15° 미만이고 중심선 1.75 m 이내이면 진출 완료로 기록한다. 도중 1.75 m를 초과한 시간과 최대 거리는 별도로 본다. 5 m 초과 시 경로 이탈로 중단하며 시뮬레이터가 도로 이탈을 판정하면 더 일찍 끝날 수 있다. 두 모델의 주행 시간이 다르면 이탈 시간만으로 비교할 수 없다.
- 위치 예측이 가깝더라도 자기 예측을 반복해서 따라가면 오차가 커질 수 있다. 개인의 회전 이력을 학습한 모델의 경로 추정과 단순 추종기의 조합을 보는 PC 실험이다. 차량의 카메라 설치·타이어·조향계와 오픈파일럿 경로 계획기, 운전자 개입 및 안전 장치는 재현하지 않는다. 실제 K5, 콤마 또는 젯슨과 통신하거나 제어를 변경하는 기능이 없다.

## 재현 조건

[캐롯 브랜치](https://github.com/go1sk1/carrot-wip-yolo26s/tree/a0d1a3666ffac3c489d9806e3a21072645575dac/openpilot/tools/sim)의 40° 일반·120° 광각 센서, RGB 변환 방식과 [동일한 MetaDrive](https://github.com/commaai/metadrive/tree/2716f55a9c7b928ce957a497a15c2c19840c08bc)를 사용한다. 기본 순환로를 양방향 각 2차로, 차로 폭 3.5 m의 X 사거리로 바꿨다. 좌회전은 안쪽 차로 반경 17 m, 우회전은 바깥 차로 반경 10 m다. 시드 0, 다른 차량 없음, 차축거리 2.85 m, 뒤 차축 기준점 거리 1.71 m, 조향비 14를 가정한다. 물리 계산 40 Hz, 예측·기록 20 Hz다. 방향지시등과 좌우회전 의도는 시험에서 제공한다.

콤마는 캐롯에 포함된 driving_supercombo.onnx를 ONNX Runtime CPU에서 실행한다. 640×400 렌더링 영상을 수평 카메라 가정으로 MED/SBIG 512×256에 투영한다. 근접 프레임 간격 0.2초, 과거 특징 24개와 의도 25개, 좌핸들, 지연 입력 0.275초와 0.575초를 사용한다. 차량에서 사용자가 따로 선택한 모델이나 설정은 조회하지 않는다. 자동학습은 TurnLab의 저장된 추론 코드를 사용하고, 결합 모델에는 직전 콤마 차선·경계 관측과 모의 속도 차분을 제공한다. 실제 환경과 가상의 외관 및 움직임 차이가 결과에 영향을 준다.

## 명령행과 개발

~~~powershell
.\K5MetaDrive.exe --run --model candidate --direction 양방향 --speed 18
.\K5MetaDrive.exe --run --model base --direction 우회전 --speed 15 --partial
.\K5MetaDrive.exe --run --result "E:\학습결과\완료폴더" --shared-only --output "E:\교차로시험"
~~~

Windows x64, CPython 3.11에서 pc/turn_sim을 작업 폴더로 사용한다. 소스 ZIP에는 같은 배포에서 사용한 TurnLab 추론 모듈이 들어 있다. 동봉된 TurnLab 모듈은 yolop-project의 e5b21267c37426c4228e3b7c5bb3f8fbeeb75759 기준이다. 학습 파일은 자동수집기에서 준비한다.

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe -B -m unittest discover -v
git clone --branch minimal https://github.com/commaai/metadrive.git engine
git -C engine checkout 2716f55a9c7b928ce957a497a15c2c19840c08bc
git clone --branch carrot-wip-hybrid --filter=blob:none --sparse https://github.com/go1sk1/carrot-wip-yolo26s.git carrot
git -C carrot sparse-checkout set openpilot/selfdrive/modeld/models
git -C carrot checkout a0d1a3666ffac3c489d9806e3a21072645575dac
Invoke-WebRequest https://github.com/commaai/metadrive/releases/download/MetaDrive-minimal/assets.zip -OutFile assets.zip
.\.venv\Scripts\python.exe -B build.py --engine engine --carrot carrot --archive assets.zip
.\.venv\Scripts\python.exe -B package_win.py dist
~~~

실행 파일은 dist/K5MetaDrive에 생성된다. 배포용 빌드는 빈 작업 폴더에서 만든다. licenses에 원본 고지와 라이선스를 보존한다.
