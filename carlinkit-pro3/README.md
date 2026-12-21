# 캐롯젯슨뷰어 카링킷 프로 3 전용 v0.1.23

[설치용 APK](CarrotJetsonViewer-CarlinkitPro3-0.1.23.apk) · [소스와 테스트](JetsonViewer-CarlinkitPro3-0.1.23-source.zip) · [검증 기록](validation.json)

## 설치와 확인

1. 정차한 상태에서 카링킷 프로 3에 APK를 내려받아 열고 **업데이트**를 누르세요. 일반판 v0.1.22가 있으면 삭제할 필요가 없습니다. 기존 앱이 전용판으로 바뀌고 저장한 주소와 자동 다운로드 설정이 유지됩니다.
2. 앱을 열어 상단에 **뷰어 v0.1.23 · 프로 3**가 표시되는지 확인하세요. 젯슨과 콤마에 연결되면 하단의 콤마 온도와 CPU, GPU, RAM 사용량을 확인할 수 있습니다.
3. 영상이 잠시 끊겨도 콤마 상태가 계속 들어오면 정보가 남습니다. 연결 해제 신호가 오거나 측정 후 7초가 지나면 **콤마 상태 대기 중**으로 바뀝니다. 새 측정값이 들어오면 자동으로 다시 표시합니다.

이번 변경은 안드로이드 앱에만 적용됩니다. 카링킷 펌웨어, 젯슨, 콤마의 업데이트나 재부팅은 필요 없습니다.

## 배포 범위

카링킷 프로 3용으로 직접 선택해 설치하는 버전입니다. 기종을 자동으로 판별해 설치를 차단하지 않습니다. 일반판과 패키지명 및 서명이 같아 두 버전을 동시에 설치할 수 없습니다. 일반판 v0.1.22는 버전이 낮아 이 APK 위에 바로 설치할 수 없습니다.

일반판의 업데이트 경로는 그대로입니다. 전용판은 android-viewer-updates-v2 브랜치의 carlinkit-pro3/channel.json에서 전용판 업데이트만 확인합니다. 동일한 배포 파일을 android-viewer-updates 브랜치의 carlinkit-pro3 폴더에서도 제공합니다.

## 표시 방식과 검증

전용판은 젯슨 화면의 기존 상태 응답을 사용합니다. 영상 재연결 때 발생하는 화면 초기화와 콤마 상태 갱신을 구분합니다. 구형 WebView에 요청 제한 시간 기능이 없으면 해당 화면에서 이를 보완합니다. 상태를 읽기 위한 추가 통신은 발생하지 않습니다.

Android 13과 15 가상 기기의 WebView 101과 124에서 1280×480 화면으로 시험했습니다. 기존 젯슨 화면과 모의 응답으로 영상 오류와 복귀, 상태 응답 중단, 콤마 연결 해제와 재연결, 이전 버전에서의 업데이트를 확인했습니다. 카링킷 프로 3 실기에서는 아직 확인하지 못했습니다.

## 빌드 및 테스트

압축의 project 폴더 옆에 tools 폴더를 두고 apktool_3.0.3.jar와 json-20250517.jar를 준비합니다. Windows에서 Android Studio JBR, Android SDK 플랫폼 36과 빌드 도구 36.0.0, Python 3.14를 사용합니다. 스크립트의 설치 경로를 환경에 맞추세요. 서명 키는 포함하지 않습니다.

- 일반 회귀 테스트는 project/test.ps1을 실행합니다.
- 빌드는 project/build.ps1을 실행합니다. 정식 서명에는 JETSON_STORE_PASSWORD 환경 변수와 -SigningKeystore 및 -KeyAlias jetsonviewer-release 인수가 필요합니다.
- 앱 테스트용 APK는 project/version-test-build.ps1에서 만듭니다. project/tests/test_pro3.py는 Pillow 및 전용 에뮬레이터 Pro3Patch33(5676), Pro3Patch35(5680)를 사용합니다. 테스트 서버는 127.0.0.1의 8787 포트에서 동작합니다. project 폴더 옆의 viewer.html과 tools/n16_cutin 안의 status.js, status.css, vpn.js에 대응하는 검증본을 사용합니다.
- 테스트에서 py -3.14 -B project/tests/test_pro3.py upgrade <기존-0.1.22.apk>로 업데이트 및 상태 표시를 확인합니다. 게시 후 같은 환경에서 py -3.14 -B project/tests/test_pro3.py readback으로 앱이 받은 파일을 설치본과 대조합니다.
- 채널 서명에는 cryptography와 별도 발행 키가 필요합니다. project/sign_channel.py에 서명된 APK 경로, 0.1.23, 24, channel.json, --key 및 발행 키 경로를 순서대로 전달합니다.
