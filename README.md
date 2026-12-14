# carrot-wip-hybrid

콤마가 기본 주행 모델을 실행하고 젯슨이 YOLO26s 객체 인식과 YOLOP 도로·차선 인식을 처리합니다. 2026년 12월 14일에 기존 `cd210-native-research`의 이력을 유지하면서 이름을 변경했습니다.

## 콤마에서 선택할 브랜치

- 분산처리를 사용하려면 [go1sk1/carrot-wip-hybrid](https://github.com/go1sk1/carrot-wip-yolo26s/tree/carrot-wip-hybrid)를 선택하세요. 이전 이름을 사용하는 기기는 정차하고 주행보조를 해제한 뒤 새 브랜치로 한 번 전환하고 다시 시작하세요. 업데이트 대상이 `go1sk1/carrot-wip-hybrid`인지 확인하세요.
- [carrot-wip](https://github.com/go1sk1/carrot-wip-yolo26s/tree/carrot-wip)과 [carrot](https://github.com/go1sk1/carrot-wip-yolo26s/tree/carrot)은 원본 미러입니다. 분산처리 연동은 `carrot-wip-hybrid`에 있습니다.
- [jetson-updates](https://github.com/go1sk1/carrot-wip-yolo26s/tree/jetson-updates)는 젯슨의 서명 업데이트 채널입니다. [분산처리 SSD 안내](https://github.com/go1sk1/carrot-wip-yolo26s/blob/jetson-updates/updates/ssd/README.md)를 참고하세요. `sync-maintenance`는 GitHub 자동화 관리 전용입니다. 이 두 브랜치는 콤마 설치 대상에서 제외하세요.

이름을 바꿔도 기존 모델, 사용자 설정과 주행 기록은 유지됩니다. [자동 병합 상세](sidevision_sync/README-KO.md)와 [과거 CD210 구성 기록](sidevision_sync/CD210-KO.md)을 참고하세요. 이전 `sidevision-review`, `jetson-sidevision-review`, `jetson-baseline-20261130` 이력은 `archive/<이전이름>-20261205` 태그에 보관했습니다. 기존 `sidevision-updates` 주소는 이전 설치본의 .21 전환 통로로 유지합니다.

## 자동 동기화

활성화 후 `Sync upstream branches`가 매시간 17분(UTC 기준, 한국에서도 매시간 17분)에 실행됩니다.
GitHub 상황에 따라 실행이 지연될 수 있습니다. Actions에서 수동 실행할 수도 있습니다.

원본의 `carrot`, `carrot-wip`만 같은 이름으로 만들거나 fast-forward 업데이트합니다.
`carrot-wip-hybrid`는 기능 보존·회귀 검사 뒤 별도 작업에서 병합합니다. 나머지 사용자 브랜치는 자동 갱신하거나 삭제하지 않습니다.
원본에서 삭제된 브랜치는 이 저장소에서도 자동으로 삭제하지 않습니다.
이력이 갈라지거나 원본이 강제로 되감긴 경우 해당 브랜치를 보존하고 작업을 실패 처리합니다.
다른 정상 브랜치는 계속 동기화합니다. Actions 실행 요약에서 결과를 확인하세요.
사용자 수정은 Sidevision 등 별도 브랜치에 보관하세요.

이 저장소는 원본과 같은 fork 네트워크에 있어 GitHub API로 기존 커밋을 참조합니다.
두 원본 미러는 커밋 참조만 앞으로 옮깁니다. 하이브리드 브랜치는 게시 인증이 없는 별도 실행기에서 검사한 뒤, 게시 실행기가 동일 브랜치·tree SHA를 재현해야 반영합니다. 강제 갱신하지 않습니다.
동기화에는 `upstream-sync` 환경의 `UPSTREAM_SYNC_TOKEN`을 사용합니다.
이 환경은 `sync-maintenance` 브랜치에서만 사용할 수 있습니다.
기본 GITHUB_TOKEN은 소스 체크아웃용 읽기 권한만 갖습니다.

## 인증 유지 관리

기존에 등록한 인증을 그대로 사용합니다. 만료 또는 권한 오류가 생길 때만 아래 설정을 확인하세요.

1. GitHub의 fine-grained personal access token을 만듭니다. 대상 소유자는 `go1sk1`, 저장소는 `carrot-wip-yolo26s` 하나만 선택합니다.
2. Repository permissions에서 `Contents: Read and write`, `Workflows: Read and write`를 설정합니다. 계정 권한이나 다른 저장소 권한은 필요하지 않습니다. 유효기간을 정하고 만료 전에 갱신하세요.
3. 저장소 Settings → Environments → `upstream-sync` → Add environment secret에 이름 `UPSTREAM_SYNC_TOKEN`으로 저장합니다. 토큰을 채팅이나 소스에 넣지 마세요.
4. 저장소 기본 브랜치를 `sync-maintenance`로 두고 `Sync upstream branches` 워크플로를 활성화합니다. 예약 실행은 기본 브랜치에서만 작동합니다.
5. Actions에서 수동 실행 후 두 대상 브랜치가 원본과 같은 커밋인지 확인합니다. 이후 매시간 자동 실행됩니다. 인증키가 없을 때의 성공 표시는 실제 동기화 성공을 뜻하지 않습니다.

공개 저장소에서 60일간 활동이 없으면 GitHub가 예약 작업을 비활성화할 수 있습니다.
그 경우 Actions에서 다시 활성화하세요.

동기화는 GitHub 저장소만 갱신하며 장치 코드, 설정, 서비스는 변경하지 않습니다.

