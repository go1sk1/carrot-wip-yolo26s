# 젯슨뷰어 GitHub 진단 접수

뷰어의 **인식 대기 원인 · 진단 정보 → GitHub로 접수**를 누르면
`go1sk1/carrot-wip-yolo26s`의 `diagnostic-reports/YYYY-MM-DD/<요청ID>.json`에
진단파일을 올리고 이슈를 만듭니다. 파일 업로드와 이슈 생성이 모두 확인된 경우에만
GitHub 이슈 번호를 **접수번호 #번호**로 표시합니다. 접수 내용 링크로 이슈를 열 수 있습니다.

파일에는 현재 대기 코드/원인, 서비스·GPU·하드웨어 진단, 주행모델 시험 상태,
최근 완료 ZIP 3개의 메타데이터와 각각 처음 20개 관측 판단을 담습니다.
각 ZIP 멤버 읽기는 128 KiB, 최종 파일은 768 KiB로 제한합니다. 누락/잘림은 파일에
표시합니다. 영상·원본 rlog·모델 파일은 전송하지 않습니다. 이름이 지정된 인증정보,
GPS 좌표, 장치 식별자는 가립니다. 자유 형식 로그의 모든 개인정보 제거를 보장하지는
않으므로 저장소 공개 범위를 확인해 주세요. 로컬 진단 파일 저장도 같은 수집기를 사용합니다.

## 업데이트 후 사용

별도 장치 설정 없이 사용할 수 있습니다. 진단 패널의 GitHub 토큰 칸에
이 저장소의 Contents·Issues 쓰기 권한을 가진 fine-grained PAT를 입력하고 접수합니다.
브라우저가 GitHub HTTPS API에 직접 전송합니다. 토큰은 젯슨 API, 진단 파일,
브라우저 저장소에 보내거나 저장하지 않으며 이슈 생성 후 입력란을 비웁니다.
접수번호는 GitHub가 반환한 실제 이슈 번호이고, 젯슨이 공개 API로 파일 SHA와
이슈의 요청 ID를 다시 확인한 뒤 보관합니다. 스마트폰과 젯슨 모두 인터넷 연결이 필요합니다.

## 선택 사항: 장치 인증 설정

관리자가 `/etc/sidevision/github-diagnostics.json`을 다음 형태로 설치해야 합니다.
토큰은 소스/릴리스/브라우저에 넣지 마세요. 파일은 root 소유, 서비스 실행 그룹 읽기만
허용하는 0640(또는 서비스 계정 전용 0600)으로 설정합니다.

```json
{"repository":"go1sk1/carrot-wip-yolo26s","token":"<장치 전용 토큰>"}
```

저장소 하나에 한정된 fine-grained PAT에 Contents: read/write와 Issues: read/write가
필요합니다. Issues가 활성화되어 있고 기본 브랜치가 진단파일 생성 커밋을 허용해야 합니다.
인증 설정이 없으면 위의 브라우저 직접 전송 방식을 사용합니다.
이 설정은 실행 시 읽으므로 토큰 교체에 뷰어 재시작이 필요하지 않습니다.

- [GitHub 파일 생성 API](https://docs.github.com/en/rest/repos/contents#create-or-update-file-contents)
- [GitHub 이슈 생성 API](https://docs.github.com/en/rest/issues/issues#create-an-issue)

## 실패 및 재시도

전송 파일과 상태는 기존 observer 쓰기 영역인 `candidates/.github-reports/`에 보관합니다.
현재 접수 한 건만 저장하므로 누적 파일 증가는 없습니다. 새 접수 성공까지 이전 미완료
접수를 덮어쓰지 않습니다. 재시도는 새 진단을 수집하지 않고 같은 요청 ID/파일을 사용합니다.
이미 올라간 파일은 Git blob SHA를 확인하여 재사용합니다. 이슈 응답이 유실되면 최근
1,000개 이슈에서 요청 ID를 찾아 실제 번호를 복구합니다. 확인하지 못한 POST는 반복하지
않으므로 중복 이슈 생성을 피하고 운영자 확인을 요청합니다. 최근 1,000개 밖으로 밀린 경우
운영자가 접수 목록에서 해당 요청 ID를 확인하고 로컬 상태를 복구해야 합니다.

POST는 기존 뷰어와 같은 직접 IP·same-origin 정책을 적용합니다. 외부 주소/저장소/토큰을
브라우저 요청으로 받을 수 없습니다. 네트워크 작업과 파일 수집은 추론 루프에서 분리됩니다.

검증: `python -m unittest tools.sidevision.test_github_diagnostics`
