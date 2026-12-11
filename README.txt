캐롯젯슨뷰어 0.1.10 — 안드로이드 업데이트 인터넷 경로 수정

0.1.9 사용자는 기존 앱을 삭제하지 말고 CarrotJetsonViewer-0.1.10.apk를 덮어 설치합니다.
0.1.9와 동일한 서명이며 저장한 젯슨 접속 주소가 유지됩니다.
원래 0.1.8 서명과는 다릅니다. 기존 android-viewer-updates 채널은 변경하지 않습니다.
0.1.10부터 android-viewer-updates-v2 채널을 확인합니다.

수정
- 젯슨 WebView용 로컬 Wi-Fi 바인딩을 유지합니다.
- 업데이트 목록 확인과 APK 다운로드만 Network.openConnection으로 인터넷 망에 연결합니다.
- 활성 VPN을 우회하지 않으며 HTTPS·파일 해시·APK 인증서·버전 검사를 유지합니다.
- DNS 실패, 시간 초과, TLS 오류, 인터넷 망 없음, 일반 확인 실패를 구분합니다.
- 확인에 실패한 경우 최신 버전이라고 표시하지 않습니다.

검증
- JVM: 자동검색 292 assertions, 업데이트 망 선택/오류 15 cases 통과.
- Android SDK 36 컴파일 및 APK v2/v3 서명 검증 통과.
- 실제 휴대폰·에뮬레이터에서 실행 검증하지 않았습니다.
  에뮬레이터 실행은 자동 승인 검토에서 정책상 차단되었습니다.

소스
base/는 기존 0.1.8 복구 바이트코드이며 patch_base.py가 자동검색 연결과
업데이트 요청 경로/오류 표시를 적용합니다. src/는 새 Java 구현입니다.
서명 비밀키와 비밀번호는 이 소스에 포함하지 않습니다.
빌드: build.ps1 -SigningKeystore <기존 0.1.9 키 경로> -KeyAlias jetsonviewer-release
환경 변수 JETSON_STORE_PASSWORD를 로컬 키 관리 경로에서 읽어 설정합니다.
필요 도구는 이전 IP 자동검색 작업의 tools/ (apktool 3.0.3, framework, json jar)입니다.
인증서 SHA256: c4d51c757562a088b90ae2626bf3d2cb62e2ffa92b92c84a6e55a973dad784dc
