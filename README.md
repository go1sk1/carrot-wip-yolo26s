# carrot-wip-hybrid

2026년 12월 16일에 기존 하이브리드 전용 수정과 추가 파일을 걷어냈습니다. 브랜치 이름은 그대로입니다. [초기화 커밋](https://github.com/go1sk1/carrot-wip-yolo26s/commit/45a8547219c265be372a825dfa6bdec00aedd4ba)의 전체 파일, 권한과 하위 모듈 참조는 [당근파일럿 원본](https://github.com/ajouatom/openpilot/commit/c05440c4f45ce72fc77c1cca6fdf06f3070c8807)과 같습니다. 이전 하이브리드에서 제공하던 젯슨 연동, 차량 인식 보정과 별도 화면은 이 기준 버전에 포함되지 않습니다. 젯슨뷰어는 별도 채널에 남아 있습니다.

## 콤마에서 사용하는 브랜치

- [carrot-wip-hybrid](https://github.com/go1sk1/carrot-wip-yolo26s/tree/carrot-wip-hybrid)는 새 개발의 기준입니다. 변경 전 기기는 업데이트 전에 로컬 수정과 설정을 보존하고, 안전하게 주차한 상태에서 대상 브랜치와 모델 호환성을 확인하세요.
- [carrot-wip](https://github.com/go1sk1/carrot-wip-yolo26s/tree/carrot-wip)과 [carrot](https://github.com/go1sk1/carrot-wip-yolo26s/tree/carrot)은 원본을 따라가는 미러입니다. sync-maintenance는 자동화 관리용입니다.

## 자동 동기화

[Sync upstream branches](https://github.com/go1sk1/carrot-wip-yolo26s/actions/workflows/sync-upstream.yml)는 한국 시간 매시 17분에 예약되며 수동으로도 실행할 수 있습니다. 실제 시작은 GitHub 상황에 따라 늦어질 수 있습니다.

1. 원본의 carrot, carrot-wip이 앞서 있으면 같은 이름의 미러를 갱신합니다.
2. 원본 carrot-wip과 미러의 커밋 및 초기화 기준을 대조합니다. 원본에 새 커밋이 없는 경우에도 현재 하이브리드의 ATC와 vturn을 검사합니다.
3. 하이브리드에만 있는 변경은 유지합니다. 양쪽이 같은 파일을 수정한 경우 아래 기준에 따라 자동 병합을 시도합니다.
4. 게시 직전에 두 브랜치를 다시 불러와 같은 병합과 검사를 반복합니다. 앞서 검증한 결과와 일치해야 일반 푸시로 게시합니다. 이 작업은 콤마나 젯슨에 코드를 설치하거나 기기를 재부팅하지 않습니다.

### 같은 파일이 바뀐 경우

공통 조상에서 두 브랜치가 바꾼 줄을 각각 구하고 원래 파일을 정확히 재현할 수 있는지 확인합니다. 서로 다른 구간의 수정과 양쪽의 동일한 변경을 합칩니다. Git에서 충돌로 표시한 인접한 함수나 같은 위치에 추가한 별개 함수도 다음 조건을 충족하면 처리합니다.

- `openpilot/`, `tools/`, `third_party/jetlink/` 아래 Python 파일은 함수, 메서드, 클래스와 변수별로 구문 트리를 비교합니다. 한 함수 안에서 양쪽이 서로 다른 동작을 수정했거나 원본에서 기존 정의를 삭제한 경우 검토가 필요합니다.
- `carrot_settings.json`은 설정 이름과 메뉴 카드 ID, `params_keys.h`는 한 줄에 정의된 설정 키를 기준으로 비교합니다. 중복된 키나 해석할 수 없는 변경은 보류합니다.
- `docs/` 아래 마크다운은 서로 다른 구간만 합칩니다. 양쪽에서 같은 위치에 문단을 넣은 경우 순서를 임의로 정하지 않습니다.

겹친 파일에서 삭제, 경로 또는 권한 변경, 바이너리, 지원하지 않는 형식(가령 `.capnp`), 1 MiB 초과 파일이 발견되거나 검토할 파일이 50개를 넘으면 게시를 보류합니다. 기준 병합본에서 하이브리드가 바꾼 파일을 원본이 그대로 채택한 이후 원본에서만 다시 바꾼 경우도 검토합니다. 이 검사로 N16 전용 파일 등이 나중에 조용히 사라지는 것을 방지합니다.

전체 결과가 예상한 파일 내용과 권한에 정확히 일치해야 합니다. 해결되지 않은 항목이 하나라도 있으면 `carrot-wip-hybrid` 전체를 직전 버전으로 유지합니다. 미러는 독립적으로 갱신됩니다.

### ATC와 vturn 보호

[12월 19일 병합본](https://github.com/go1sk1/carrot-wip-yolo26s/commit/0d0f568a3b97f3c26b7a39619af06369e56c36c3)의 ATC와 vturn 동작을 유지한 [12월 20일 병합본](https://github.com/go1sk1/carrot-wip-yolo26s/commit/72ef2075190e57c55c8125fdd5960002aa91fa7c)을 기준으로 검사합니다. 소형 화면에서 Parallax 모드 이름의 길이에 따라 글자 크기를 조정합니다. NOO 표시와 OBD 정보는 같은 테두리 안에 그립니다.

- 공통 ATC와 순정 내비 ATC의 분기 사전 차로 이동 메뉴, 두 설정의 정의와 저장 속성, 기본값 꺼짐
- 설정을 읽고 적용하는 부분, 사전 차로 이동과 자동 좌측 변경 조건, 시작 전 입력 검사
- 일반형과 소형 화면에서 vturn을 cam과 같은 자리에 그리는 부분, curve와 ramp의 별도 표시 및 중복 방지

파일이 달라지면 해당 설정과 파이썬 구문 트리를 비교합니다. 후보 코드는 실행하지 않습니다. 이전 수정 커밋이 이력에 남아 있어도 실제 내용이 빠지거나 보호 대상이 달라지면 하이브리드 게시를 중단합니다.

### 결과 확인

[실행 요약과 검사 로그](https://github.com/go1sk1/carrot-wip-yolo26s/actions/workflows/sync-upstream.yml)에서 `unchanged`는 새 변경이 없어 게시를 건너뛰었다는 뜻입니다. 게시 후보의 `auto_merged`에는 자동으로 합친 경로가 표시됩니다. 검토가 필요한 충돌은 양쪽 커밋, 경로별 보류 사유와 자동 병합 수를 보고합니다. 보호 파일이 목록에 포함됐다는 표시는 해당 경로에 검토가 필요하다는 뜻입니다. ATC 또는 vturn 동작 변경 여부는 별도로 검증합니다. 대량 변경은 파일별 검사를 시작하기 전에 보류합니다.

보호 대상 동작을 의도적으로 바꿀 때는 양쪽 변경과 N16, ATC, 두 화면의 동작을 검토하고 회귀 검사를 진행합니다. `hybrid_sync.py`의 `RESTORED`는 두 번째 부모가 원본 `carrot-wip`인 검토 완료 병합 커밋으로 갱신합니다. 자동화는 `python3 -B -m unittest test_hybrid_sync test_sync_upstream`으로 검증합니다. 정적 검사만으로 주행 모델 성능과 실기기 동작을 확인할 수는 없습니다.
