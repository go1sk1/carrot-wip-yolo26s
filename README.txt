# 캐롯젯슨뷰어 0.1.18

[서명 APK](CarrotJetsonViewer-0.1.18.apk) · [대응 소스](JetsonViewer-0.1.18-source.zip)

**설정 · 업데이트**에서 **새 버전 확인**과 **이전 버전 복구** 사이에 **설정 업데이트**가 항상 표시됩니다. 복구할 버전이 없으면 **새 버전 확인** 옆에 표시됩니다. 젯슨 2026.12.14.48에서 파일 설치 후 전환을 기다리는 경우에도 사용할 수 있습니다. 휴대폰의 기존 앱을 삭제하지 않고 위의 APK를 설치하세요.

1. 차량은 주차하고 주행보조를 해제합니다. USB 백업이 끝났는지 확인합니다. **설정 업데이트**를 누르면 현재 실행 중인 젯슨 프로그램과 관리자 파일이 일치하는지 다시 확인합니다. 관리자를 갱신해야 할 때만 설치 확인창이 열립니다. 기존 젯슨 화면은 확인창에 최초 설정이라고 표시할 수 있습니다. 설정 이력이 없으면 **최초 설정 설치**가 나타납니다.
2. **부팅 예약 준비 중**에는 젯슨 전원을 유지합니다. 설정을 마친 뒤 **설정 후 젯슨 재부팅** 또는 **젯슨 재부팅 후 적용**이 나타나면 직접 재부팅하거나 자동 재부팅을 기다립니다. 다시 연결되면 실행 중인 버전을 확인합니다. PC에서 사용 중이고 콤마 오프로드가 확인된 경우에도 직접 재부팅할 수 있습니다.
3. 이미 현재 버전과 맞으면 최신이라고 표시하며 다시 설치하지 않습니다. 관리자 상태를 읽을 수 없다는 안내가 나오면 젯슨 연결을 확인합니다. 주행 중, 차량 신호가 불확실하거나 백업 중에는 재부팅을 강제하지 마세요.

젯슨 mobile19부터 일반 젯슨 업데이트는 P단 정차와 주행보조 해제 또는 콤마 오프로드 상태가 5초간 확인될 때 뷰어와 인식 서비스를 함께 전환합니다. 부팅이 필요한 변경이나 안드로이드 앱도 함께 예약한 경우에는 젯슨을 재부팅합니다.

앱은 기존 젯슨 화면에 관리자 상태를 추가하며, 조작 시 젯슨의 기존 확인창과 권한 검사를 사용합니다. 새 젯슨 화면에 동일한 기능이 있으면 중복 표시하지 않습니다. 안드로이드 앱 자동 다운로드와 재연결 후 설치 절차는 기존 버전과 같습니다.

## 빌드와 시험

project와 같은 위치의 tools 폴더에 apktool_3.0.3.jar와 json-20250517.jar를 두고 build.ps1에 지정된 Android SDK와 JDK를 사용합니다. 서명 비밀번호는 JETSON_STORE_PASSWORD 환경 변수로 전달합니다. 배포본에는 개인키와 비밀번호가 없습니다. base에는 원본 바이트코드가 있으며 patch_base.py가 변경 사항을 적용합니다. stubs는 컴파일에만 사용됩니다.

    .\project\build.ps1 -SigningKeystore <release.p12> -KeyAlias jetsonviewer-release
    .\project\test.ps1
    .\project\version-test-build.ps1
    .\project\boot-test-build.ps1

APK 서명, 패키지, 버전, 업그레이드를 검증한 뒤 sign_channel.py로 채널을 만듭니다. 다음 배포에도 채널의 parkSignature가 있어야 앱 단독 P단 재부팅을 예약할 수 있습니다. Python cryptography 모듈과 기존 젯슨 앱 배포용 Ed25519 키가 필요합니다. 버전명과 코드는 검증한 APK에 맞춥니다. 두 업데이트 채널에 동일한 파일을 올립니다.

    python project/sign_channel.py build/ipscan/CarrotJetsonViewer-0.1.18.apk 0.1.18 19 channel.json --key <publisher.pem>

Android 15 시험은 전용 에뮬레이터 ViewerPark018을 포트 5632에서 사용합니다. 젯슨 2026.12.14.48의 wifi_view.html을 project 폴더 옆에 둡니다. 기존 0.1.17 앱과 boot-tests의 seed 단계로 시험용 주소 10.0.2.2를 저장합니다. 전용 에뮬레이터에서만 전체 화면 안내를 닫고 기존 앱 위에 새 APK를 설치합니다.

    py -3.14 -B project/tests/test_viewer_header.py 960x1920 1920x960
    py -3.14 -B project/tests/test_update_recovery.py

관리자 시험은 로컬 서버에서 상태를 모의하고 확인창 응답을 대체합니다. 실제 앱에서 터치, 확인 취소, 설정 요청, 부팅 예약 전 재부팅 버튼 숨김, 예약 후 재부팅 요청 순서를 확인합니다. 차량 제어나 실제 재부팅은 실행하지 않습니다.

별도 부팅 예약 시험용으로 fixture 폴더에 project와 tools를 복사하고 patch_base.py의 출력 버전을 0.1.19과 코드 19로 바꿔 같은 APK 서명 키로 빌드합니다. 시험용 채널은 임시 키로 서명하며 배포하지 않습니다.

    python project/sign_channel.py fixture/build/ipscan/CarrotJetsonViewer-0.1.18.apk 0.1.19 20 fixture/channel.json --fixture

기존 0.1.17 설치 상태에서 py -3.14 -B project/tests/test_boot_install.py를 실행합니다. 설치 확인 후 시험 APK로 교체한 다음 같은 명령 끝에 updated를 붙여 예약 정리를 확인합니다.
