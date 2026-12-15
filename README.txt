# 캐롯젯슨뷰어 0.1.19

[안드로이드 앱 설치](CarrotJetsonViewer-0.1.19.apk) · [소스와 시험](JetsonViewer-0.1.19-source.zip)

## 휴대폰에서 앱만 업데이트하기

0.1.19부터 인터넷이 되는 휴대폰에서 **앱 새 버전 확인**을 누르면 됩니다. 젯슨을 켜거나 연결할 필요가 없습니다. 앱 업데이트는 젯슨에 재부팅을 요청하지 않습니다.

**0.1.16~0.1.18을 쓰고 있다면** 기존 앱이 젯슨 재부팅을 기다릴 수 있습니다. 이번에는 위의 APK를 휴대폰에서 직접 열고 기존 앱 위에 설치하세요. 기존 앱을 지우지 않으면 접속 주소와 자동 다운로드 설정이 유지됩니다. 구형 앱에서 이미 젯슨에 보낸 예약이 있으면 그 예약은 남아 있을 수 있습니다.

- 젯슨 연결 전에는 **접속 주소 전환** 창이나 연결 대기 화면에서 **앱 새 버전 확인**을 누르세요.
- 연결 중에는 **설정 · 업데이트 → 안드로이드 앱 업데이트 → 앱 새 버전 확인**으로 들어가세요.
- **다운로드 및 설치**를 누르면 앱의 패키지, 버전, 파일 크기, SHA-256, 서명 인증서를 검증한 뒤 안드로이드 설치 화면을 엽니다. 필요할 때 설치 권한을 허용하고 설치를 확인하세요. 취소한 경우 다시 시도할 수 있습니다.
- 자동 다운로드를 켜면 미리 받아 둡니다. 연결 대기 화면에 받은 버전의 설치 버튼이 표시됩니다. 설치는 직접 선택할 때만 요청합니다. 운전 중에는 조작하지 마세요.

## 젯슨 본체 업데이트

젯슨 프로그램은 별도로 적용됩니다. 젯슨 **설정 · 업데이트**에서 **새 버전 확인** 옆의 **설정 업데이트**는 실행 중인 젯슨 프로그램과 관리자 파일을 대조합니다. 복구할 버전이 있으면 같은 줄 오른쪽에 **이전 버전 복구**가 표시됩니다. 이미 최신 상태면 설정을 다시 설치하지 않습니다.

젯슨 2026.12.14.48에서 계속 주차 후 전환 대기라면 주차하고 주행보조와 백업을 마친 뒤 **설정 업데이트**를 누르세요. 관리자 갱신이 필요하면 설치 확인창이 뜹니다. 구형 화면에서는 최초 설정이라고 표시될 수 있습니다. **부팅 예약 준비 중**에는 전원을 유지하세요. **부팅 적용 예약됨**이나 재부팅 안내가 나타난 뒤 젯슨을 재부팅하면 예약한 버전이 적용됩니다. 다시 연결된 후 실행 중인 버전을 확인하세요.

젯슨 관리자 mobile18에서 젯슨 본체 업데이트가 설치되면 P단 정차·주행보조 해제 또는 콤마 오프로드를 5초간 확인한 뒤 젯슨 전체가 재부팅됩니다. USB 백업 중이거나 신호가 불확실하면 기다립니다. 구형 관리자에서는 최초 한 번 직접 재부팅이 필요할 수 있습니다.

## 빌드와 검증

project 폴더 옆에 tools 폴더를 만들고 apktool_3.0.3.jar와 json-20250517.jar를 둡니다. build.ps1에 지정된 Android SDK와 JDK를 사용합니다. base는 원본 바이트코드, stubs는 컴파일용 선언입니다. patch_base.py가 변경을 반영합니다. 기존 키의 서명 비밀번호는 JETSON_STORE_PASSWORD 환경 변수로 전달합니다. 개인키와 암호는 배포 파일에 포함하지 않습니다.

    .\project\build.ps1 -SigningKeystore <release.p12> -KeyAlias jetsonviewer-release
    .\project\test.ps1
    .\project\version-test-build.ps1
    .\project\boot-test-build.ps1

APK의 서명·패키지·버전을 확인한 뒤 Python cryptography로 두 배포 채널의 공통 channel.json을 생성합니다. installPolicy가 android-only-v1인 본문에 releaseSignature를 발급합니다. 구형 재부팅 요청용 parkSignature는 발급하지 않습니다.

    python project/sign_channel.py build/ipscan/CarrotJetsonViewer-0.1.19.apk 0.1.19 20 channel.json --key <publisher.pem>

시험은 전용 Android 15 에뮬레이터 ViewerPark019를 포트 5634에서 사용합니다. 젯슨 2026.12.14.48의 wifi_view.html을 project 폴더 옆에 둡니다. 0.1.18과 계측용 tests.apk를 설치하고 BootInstrumentation의 seed 단계로 시험용 주소를 저장합니다. 기존 앱 위에 새 APK를 설치해 주소와 설정이 유지되는지 확인합니다.

    py -3.14 -B project/tests/test_viewer_header.py 960x1920 1920x960
    py -3.14 -B project/tests/test_update_recovery.py

독립 설치 시험은 fixture 폴더에 project와 tools를 복사한 뒤 복사본 patch_base.py의 출력 버전과 코드를 0.1.20과 21로 바꿔 같은 키로 빌드합니다. 시험용 채널은 일회용 키로 서명하며 배포하지 않습니다.

    python project/sign_channel.py fixture/build/ipscan/CarrotJetsonViewer-0.1.19.apk 0.1.20 21 fixture/android-only.json --fixture
    py -3.14 -B project/tests/test_boot_install.py

가상의 젯슨은 모든 요청에 HTTP 503을 반환합니다. 자동 다운로드 보류와 파일 준비, 설치 권한, 사용자 설치 요청, 젯슨 부팅 조회·재부팅 요청이 없는지 검사합니다. 시험 기기의 안드로이드 설치 확인 뒤 같은 명령 끝에 updated를 붙여 앱 교체 및 설치 기록 정리를 확인합니다.
