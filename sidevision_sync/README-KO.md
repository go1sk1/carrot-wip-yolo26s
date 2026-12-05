# Sidevision 및 CD210 자동 동기화

흐름: `ajouatom/openpilot:carrot-wip` → 내 저장소의 `carrot-wip` → 각각 검사한 `sidevision-review`와 `cd210-native-research` → 당근웹의 `git pull` → 현재 선택한 콤마 로컬 브랜치.

매시간 17분에 기존 `Sync upstream branches` 작업이 실행됩니다. GitHub 사정에 따라 예약 실행이 늦어질 수 있습니다. `sync-maintenance`가 기본 브랜치이며 Actions에서 수동 실행도 가능합니다.

1. 기존 `carrot`, `carrot-wip` 미러는 원본의 앞으로 이동한 이력만 가져옵니다. 사용자 브랜치를 미러로 덮어쓰지 않습니다.
2. 두 사용자 브랜치와 `carrot-wip`의 실제 Git 병합을 각각 격리된 공간에서 만듭니다. 확인된 기존 이력이 삭제됐거나 충돌하면 해당 브랜치를 보류합니다.
3. 사용자 추가 기능만 수정한 파일은 바이트/모드 그대로 보존합니다. 양쪽이 수정한 파일은 양쪽 추가·제거 내용이 모두 남는지 검사합니다. 애매한 겹침은 수동 검토가 필요합니다.
4. Jetlink 연결·전송·출력, 객체인식 조회, QR, 차량 상태 API, 브랜치 선택, 원본 차선/신호/안내음 회귀 검사를 실행합니다. CD210에는 모델 선택 왕복·원본 모델 캐시 보존·FP32/FP16 시간 이력 검사도 추가합니다. 테스트 누락이나 예상하지 못한 skip도 실패입니다.
5. 별도 게시 작업이 같은 병합을 다시 만들고 검사한 tree SHA와 비교합니다. 원본과 대상 브랜치가 바뀌었으면 다음 실행으로 넘깁니다. 기존 인증으로 일반 push만 하며 force push·충돌 자동 무시는 하지 않습니다.

실패하면 Actions 실행에 원인이 남고 해당 사용자 브랜치는 마지막 통과 상태를 유지합니다. 두 브랜치의 검증 결과를 서로 바꾸어 게시할 수 없습니다. 충돌하지 않는 다른 사용자 브랜치는 독립적으로 진행합니다.

콤마에서는 현재 선택한 브랜치와 같은 이름의 원격 브랜치를 추적해야 합니다. 예를 들어 `cd210-native-research`는 `go1sk1/cd210-native-research`, `sidevision-review`는 `go1sk1/sidevision-review`입니다. 다른 remote 이름을 쓰면 그 remote의 같은 브랜치를 추적해야 합니다. `git pull`은 검사된 사용자 브랜치를 받는 단계입니다. 로컬에 직접 수정한 내용이 있으면 Git이 충돌/분기를 보고할 수 있습니다.

`sidevision-review`는 기존 사용자·공유 SSD와 복귀 기준으로 계속 보존합니다. CD210 브랜치는 별도 Jetson native 호스트 패키지를 필요로 합니다. [설치 조건과 검증 범위](CD210-KO.md)를 먼저 읽으세요.

최초 CD210 등록은 기기에서 내보낸 Git bundle과 14개 파일의 원본/수정 해시를 검증합니다. 커밋 `21ed60919ae13c4de3e45bb588c772ef537b7dd7`과 부모 `0c8d77d8f23a95750c3063e2db14c6e9ec237c09`를 그대로 보존합니다. 이 가져오기 작업은 정해진 첫 관리 브랜치 push에서만 실행되며 예약 실행이나 이후 push는 삭제한 CD210 브랜치를 다시 만들지 않습니다. 이미 게시된 동일/후속 이력을 되돌리지 않습니다.

이 자동화는 GitHub 코드만 갱신합니다. 콤마·젯슨에 자동 설치하거나 재부팅하지 않습니다. Jetson 앱의 서명 업데이트 채널, 모델 가중치, USB 주행기록 및 연구 후보는 변경하지 않습니다. CPU 회귀 검사가 전체 native 빌드나 실차 주행 검증을 대신하지는 않습니다.

관리: [Actions 실행 기록](https://github.com/go1sk1/carrot-wip-yolo26s/actions/workflows/sync-upstream.yml). 자동 병합 스크립트는 `sync-maintenance`의 `sidevision_sync/`에만 있습니다. 기존 `upstream-sync` 환경의 `UPSTREAM_SYNC_TOKEN`을 그대로 사용합니다. 권한 거절 시 우회하지 않고 실패로 남깁니다.
