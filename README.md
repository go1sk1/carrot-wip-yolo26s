# 당근 브랜치와 Sidevision

> 상태 (2026-12-03): 예약 자동 실행을 준비했으며 사용자 인증키 등록이 필요합니다. 기본 GITHUB_TOKEN으로 실행했을 때 GitHub가 브랜치 갱신을 HTTP 403 `Resource not accessible by integration`으로 거절했습니다. 아래 인증키가 없으면 실행은 동기화를 건너뛰고 대기 상태를 요약에 표시합니다. 실제 두 브랜치 동기화 성공을 확인하기 전에는 인증 완료로 간주하지 마세요.

이 관리 브랜치 `sync-maintenance`는 GitHub 자동 동기화 관리 전용입니다.
장치 설치 대상으로 선택하지 마세요.

## 장치에서 선택할 브랜치

- [carrot](../../tree/carrot): ajouatom/openpilot의 carrot
- [carrot-wip](../../tree/carrot-wip): ajouatom/openpilot의 carrot-wip
- [sidevision-review](../../tree/sidevision-review): 사용자 Sidevision
- 자동 동기화 대상은 정확히 `carrot`, `carrot-wip` 두 개뿐입니다.
- 이미 존재하는 나머지 브랜치는 보존하지만 새로 복사하거나 자동 갱신하지 않습니다.

## 자동 동기화

활성화 후 `Sync upstream branches`가 매시간 17분(UTC 기준, 한국에서도 매시간 17분)에 실행됩니다.
GitHub 상황에 따라 실행이 지연될 수 있습니다. Actions에서 수동 실행할 수도 있습니다.

원본의 `carrot`, `carrot-wip`만 같은 이름으로 만들거나 fast-forward 업데이트합니다.
Sidevision을 포함한 다른 모든 브랜치는 자동 생성·갱신·삭제 대상에서 제외합니다.
원본에서 삭제된 브랜치는 이 저장소에서도 자동으로 삭제하지 않습니다.
이력이 갈라지거나 원본이 강제로 되감긴 경우 해당 브랜치를 보존하고 작업을 실패 처리합니다.
다른 정상 브랜치는 계속 동기화합니다. Actions 실행 요약에서 결과를 확인하세요.
사용자 수정은 Sidevision 등 별도 브랜치에 보관하세요.

이 저장소는 원본과 같은 fork 네트워크에 있어 GitHub API로 기존 커밋을 참조합니다.
원본 코드를 실행하거나 병합 커밋을 만들지 않으며 강제 갱신하지 않습니다.
동기화에는 `upstream-sync` 환경의 `UPSTREAM_SYNC_TOKEN`을 사용합니다.
이 환경은 `sync-maintenance` 브랜치에서만 사용할 수 있습니다.
기본 GITHUB_TOKEN은 소스 체크아웃용 읽기 권한만 갖습니다.

## 최초 인증 설정

1. GitHub의 fine-grained personal access token을 만듭니다. 대상 소유자는 `go1sk1`, 저장소는 `carrot-wip-yolo26s` 하나만 선택합니다.
2. Repository permissions에서 `Contents: Read and write`, `Workflows: Read and write`를 설정합니다. 계정 권한이나 다른 저장소 권한은 필요하지 않습니다. 유효기간을 정하고 만료 전에 갱신하세요.
3. 저장소 Settings → Environments → `upstream-sync` → Add environment secret에 이름 `UPSTREAM_SYNC_TOKEN`으로 저장합니다. 토큰을 채팅이나 소스에 넣지 마세요.
4. 저장소 기본 브랜치를 `sync-maintenance`로 두고 `Sync upstream branches` 워크플로를 활성화합니다. 예약 실행은 기본 브랜치에서만 작동합니다.
5. Actions에서 수동 실행 후 두 대상 브랜치가 원본과 같은 커밋인지 확인합니다. 이후 매시간 자동 실행됩니다. 인증키가 없을 때의 성공 표시는 실제 동기화 성공을 뜻하지 않습니다.

공개 저장소에서 60일간 활동이 없으면 GitHub가 예약 작업을 비활성화할 수 있습니다.
그 경우 Actions에서 다시 활성화하세요.

동기화는 GitHub 저장소만 갱신하며 장치 코드, 설정, 서비스는 변경하지 않습니다.
