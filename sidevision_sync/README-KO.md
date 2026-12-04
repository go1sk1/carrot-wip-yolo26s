# sidevision-review 자동 동기화

흐름: `ajouatom/openpilot:carrot-wip` → 내 저장소의 `carrot-wip` → 검사한 병합 결과를 `sidevision-review` → 당근웹의 `git pull` → 콤마 로컬.

매시간 17분에 기존 `Sync upstream branches` 작업이 실행됩니다. GitHub 사정에 따라 예약 실행이 늦어질 수 있습니다. `sync-maintenance`가 기본 브랜치이며 Actions에서 수동 실행도 가능합니다.

1. 기존 `carrot`, `carrot-wip` 미러는 원본의 앞으로 이동한 이력만 가져옵니다. 사용자 브랜치를 미러로 덮어쓰지 않습니다.
2. `sidevision-review`와 `carrot-wip`의 실제 Git 병합을 격리된 공간에서 만듭니다. 확인된 기존 이력이 삭제됐거나 충돌하면 중단합니다.
3. 사용자 추가 기능만 수정한 파일은 바이트/모드 그대로 보존합니다. 양쪽이 수정한 파일은 양쪽 추가·제거 내용이 모두 남는지 검사합니다. 애매한 겹침은 수동 검토가 필요합니다.
4. Jetlink 연결·전송·출력, 객체인식 조회, QR, 차량 상태 API, 브랜치 선택, 원본 차선/신호/안내음 회귀 검사를 실행합니다. 테스트 누락이나 예상하지 못한 skip도 실패입니다.
5. 별도 게시 작업이 같은 병합을 다시 만들고 검사한 tree SHA와 비교합니다. 원본과 대상 브랜치가 바뀌었으면 다음 실행으로 넘깁니다. 기존 인증으로 일반 push만 하며 force push·충돌 자동 무시는 하지 않습니다.

실패하면 Actions 실행에 원인이 남고 `sidevision-review`는 마지막 통과 상태를 유지합니다. 콤마는 그 상태를 계속 사용할 수 있습니다. 문제가 있는 원본 변경을 억지로 반영하지 않습니다.

콤마에서는 현재 브랜치가 `sidevision-review`, 추적 브랜치가 `go1sk1/sidevision-review`여야 합니다. 다른 remote 이름을 쓰면 그 remote의 같은 브랜치를 추적해야 합니다. `git pull`은 원본 carrot-wip을 직접 병합하는 명령이 아니라 이 검사된 사용자 브랜치를 받는 단계입니다. 로컬에 직접 수정한 내용이 있으면 Git이 충돌/분기를 보고할 수 있습니다.

이 자동화는 GitHub 코드만 갱신합니다. 콤마·젯슨에 자동 설치하거나 재부팅하지 않습니다. Jetson 앱의 서명 업데이트 채널, 모델 가중치, USB 주행기록 및 연구 후보는 변경하지 않습니다. CPU 회귀 검사가 전체 native 빌드나 실차 주행 검증을 대신하지는 않습니다.

관리: [Actions 실행 기록](https://github.com/go1sk1/carrot-wip-yolo26s/actions/workflows/sync-upstream.yml). 자동 병합 스크립트는 `sync-maintenance`의 `sidevision_sync/`에만 있습니다. 기존 `upstream-sync` 환경의 `UPSTREAM_SYNC_TOKEN`을 그대로 사용합니다. 권한 거절 시 우회하지 않고 실패로 남깁니다.
