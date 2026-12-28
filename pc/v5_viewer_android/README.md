# 캐롯 v5 경로뷰어 0.1.0

콤마의 Carrot Web에서 원래 모델 경로와 같은 프레임의 개인 v5 보정 제안을 읽는 전용 Android 앱이다. 패키지는 `kr.carrot.v5viewer`이며 기존 뷰어와 별도로 설치된다. 콤마 연결 화면만 있고 추가 연산 기기나 원격 관리 설정은 없다.

휴대폰과 콤마를 같은 Wi-Fi 또는 핫스팟에 연결하고 **콤마 자동 찾기**를 누르거나 콤마의 현재 IP를 입력한다. 포트는 7000, 화면은 `/turnlab/`이다. 경로 비교를 지원하는 `carrot-wip-hybrid` 버전과 콤마에 이미 등록한 개인 v5가 필요하다. 앱 설치만으로 개인 모델을 만들거나 조향을 활성화하지 않는다.

파란 실선은 콤마 원래 경로, 주황 점선은 v5 제안이다. 종·횡축은 같은 미터 비율이고 보정량을 확대하거나 속도에 따라 줄이지 않는다. **보정 제안 · 반영 미확인**과 **조향목표 반영**은 구분된다. 후자는 콤마가 발행한 현재 프레임의 제어 상태를 확인한 경우만 표시하며, 실측 차량 이동 궤적이라는 뜻은 아니다. 연결·데이터가 만료되면 경로를 지운다.

인터넷과 네트워크 상태 권한만 사용한다. 카메라, CAN 송신, 파일 접근, JavaScript 네이티브 명령 연결, 차량 설정 변경 기능은 없다. 자동 검색은 현재 사설 LAN의 읽기 전용 서비스 식별 요청만 사용한다. 앱의 Wi-Fi 경로 지정은 이 앱 프로세스에만 적용된다.

## 빌드

Windows PowerShell, JDK 21 이상, Android SDK platform 36 및 build-tools 36.0.0을 사용한다. `JAVA_HOME`, `ANDROID_HOME`으로 도구 위치를 지정할 수 있다. Gradle·외부 앱 소스·에뮬레이터는 빌드에 필요 없다.

```powershell
./build.ps1 -Out E:/Build/CarrotV5Viewer
# 서명할 때는 V5_STORE_PASSWORD 환경변수와 실제 키를 사용한다.
./build.ps1 -Out E:/Build/CarrotV5Viewer -SigningKeystore $keystore -KeyAlias $alias
```

서명키·비밀번호는 소스나 배포 ZIP에 넣지 않는다. 서명 빌드는 `CarrotV5Viewer-0.1.0.apk`를 생성하고 APK 서명을 검사한다. 소스 ZIP에는 이 폴더 전체가 포함된다.

## 화면 검증

`openpilot/selfdrive/turnlab/tests/viewer_fixture.py`는 루프백 전용 모의 서버다. `tests/V5Instrumentation.java`는 실제 앱의 연결 버튼과 WebView, 사설 주소 제한, 제안/목표 구분, 원래 보정량, 만료, 통신 오류, 백그라운드 정지를 검사한다. 시험 환경은 Android 35 에뮬레이터와 호스트의 `10.0.2.2:7000` 모의 서버이며 화면에 **모의 입력 · 화면 시험**이 표시된다. 실제 주행 검증이 아니다.

```powershell
./test.ps1 -Out E:/Build/CarrotV5Tests -SigningKeystore $keystore -KeyAlias $alias -Serial $testDevice
```

시험 기기에 본 APK와 모의 서버가 먼저 준비되어 있어야 한다. 시험용 APK는 운영 APK에 포함되지 않는다.
