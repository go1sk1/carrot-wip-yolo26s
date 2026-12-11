# 젯슨뷰어 진단 접수

뷰어의 **인식 대기 원인 · 진단 정보 → 진단로그 접수**를 누르면 기존 캐롯캐스트 접수 서버가
`go1sk1/carrot-wip-yolo26s`에 진단 JSON과 이슈를 등록하고 **JS-이슈번호**를 반환합니다.
뷰어에 토큰·계정 입력이 필요하지 않습니다. 인증은 서버의 Script Properties에서만 관리합니다.
스마트폰은 젯슨뷰어에 연결하고, 젯슨에는 인터넷 연결이 필요합니다.

진단파일에는 인식 대기 원인, 상세 진단, 주행모델 시험 상태, 최근 완료 기록 3개의 각 첫
20프레임 판단 데이터가 들어갑니다. 파일 크기는 768 KiB로 제한하고 누락·잘림을 표시합니다.
영상·원본 rlog는 포함하지 않습니다. 지정된 인증정보·GPS·장치 식별 필드는 가립니다.
자유 형식 로그의 모든 개인정보 제거를 보장하지는 않으며 대상 저장소는 공개 저장소입니다.

전송 실패 시 같은 요청 ID와 파일로 재시도합니다. 서버는 파일 SHA와 실제 이슈를 확인한 뒤만
접수번호를 반환합니다. 응답 유실·중복 클릭 시 기존 이슈를 찾아 복구합니다.
구버전에서 준비된 미완료 파일과 완료 접수 이력은 유지됩니다. 구버전의 토큰 설정 파일은
더 이상 읽거나 사용하지 않습니다. 파일 수집과 네트워크 전송은 추론 호출과 분리됩니다.

## 서버 유지보수

기존 Apps Script 프로젝트의 `JetsonDiagnostics.gs`와 schema 12 분기를 사용합니다.
이 경로는 지정 저장소의 `diagnostic-reports/` JSON 파일과 진단 이슈만 생성합니다.
서버 전용 `JETSON_GITHUB_TOKEN`은 해당 저장소 Contents·Issues 읽기/쓰기 권한만 필요합니다.
저장소 Settings → General → Features의 Issues가 활성화되어 있어야 합니다.
현재 서버 인증 만료일은 2027-12-11이며 서버 관리자가 만료 전에 갱신합니다.
토큰은 소스·업데이트·응답·진단파일에 넣지 않습니다. 다른 캐롯캐스트 접수 schema와 기존
GITHUB_TOKEN은 변경하지 않습니다. 파일 무결성, 고정 경로, 크기 제한, 분당/일일 한도,
서버 잠금, 중복 복구를 적용합니다. 확인되지 않은 이슈 POST는 반복하지 않습니다.

검증: `python -m unittest tools.sidevision.test_github_diagnostics`
및 `node tools/sidevision/server/test_jetson_intake.js`, `node tools/sidevision/test_github_diagnostics.js`.
