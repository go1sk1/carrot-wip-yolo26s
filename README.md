# carrot-wip-hybrid

2026년 12월 16일에 기존 하이브리드 전용 수정과 추가 파일을 걷어냈습니다. 브랜치 이름은 그대로입니다. [초기화 커밋](https://github.com/go1sk1/carrot-wip-yolo26s/commit/45a8547219c265be372a825dfa6bdec00aedd4ba)의 전체 파일, 권한과 하위 모듈 참조는 [당근파일럿 원본](https://github.com/ajouatom/openpilot/commit/c05440c4f45ce72fc77c1cca6fdf06f3070c8807)과 같습니다. 이전 하이브리드에서 제공하던 젯슨 연동, 차량 인식 보정과 별도 화면은 이 기준 버전에 포함되지 않습니다. 젯슨뷰어는 별도 채널에 남아 있습니다.

## 콤마에서 사용하는 브랜치

- [carrot-wip-hybrid](https://github.com/go1sk1/carrot-wip-yolo26s/tree/carrot-wip-hybrid)는 새 개발의 기준입니다. 변경 전 기기는 업데이트 전에 로컬 수정과 설정을 보존하고, 안전하게 주차한 상태에서 대상 브랜치와 모델 호환성을 확인하세요.
- [carrot-wip](https://github.com/go1sk1/carrot-wip-yolo26s/tree/carrot-wip)과 [carrot](https://github.com/go1sk1/carrot-wip-yolo26s/tree/carrot)은 원본을 따라가는 미러입니다. sync-maintenance는 자동화 관리용입니다.

## 자동 동기화

[Sync upstream branches](https://github.com/go1sk1/carrot-wip-yolo26s/actions/workflows/sync-upstream.yml)는 한국 시간 매시 17분에 예약되며 수동으로도 실행할 수 있습니다. 실제 시작은 GitHub 상황에 따라 늦어질 수 있습니다.

1. 원본의 carrot, carrot-wip이 앞서 있으면 같은 이름의 미러를 갱신합니다.
2. 원본 carrot-wip과 미러의 커밋 및 초기화 기준을 대조합니다. 원본에 새 커밋이 없는 경우에도 현재 하이브리드의 ATC와 vturn을 검사합니다.
3. 하이브리드만 수정한 파일은 보존합니다. 양쪽이 같은 파일을 다르게 수정했거나 이력이 달라지면 자동 게시를 보류합니다. 병합 결과에도 아래 보호 검사를 적용합니다.
4. 별도 게시 작업에서 원본과 브랜치를 다시 불러와 같은 병합과 검사를 반복합니다. 검증한 결과와 일치해야 일반 푸시로 게시합니다. 자동화가 콤마나 젯슨에 설치하거나 기기를 재부팅하지 않습니다.

### ATC와 vturn 보호

[2026년 12월 18일 복원본](https://github.com/go1sk1/carrot-wip-yolo26s/commit/319d14636d4e418b6d4d61f5b2557f0c1a15f83b)을 기준으로 다음 항목을 확인합니다.

- 공통 ATC와 순정 내비 ATC의 분기 사전 차로 이동 메뉴, 두 설정의 정의와 저장 속성, 기본값 꺼짐
- 설정을 읽고 적용하는 부분, 사전 차로 이동과 자동 좌측 변경 조건, 시작 전 입력 검사
- 일반형과 소형 화면에서 vturn을 cam과 같은 자리에 그리는 부분, curve와 ramp의 별도 표시 및 중복 방지

파일이 달라지면 해당 설정과 파이썬 구문 트리를 비교합니다. 후보 코드는 실행하지 않습니다. 이전 수정 커밋이 이력에 남아 있어도 실제 내용이 빠지거나 보호 대상이 달라지면 하이브리드 게시를 중단합니다. 원본 미러는 독립적으로 갱신됩니다.

게시가 보류되면 [검사 로그](https://github.com/go1sk1/carrot-wip-yolo26s/actions/workflows/sync-upstream.yml)에서 파일을 확인하고 양쪽 변경을 검토합니다. 의도적으로 보호 대상 동작을 바꿀 때는 ATC와 두 화면의 회귀 검사를 통과한 하이브리드 커밋으로 `hybrid_sync.py`의 `RESTORED`를 갱신하고 `python3 -B -m unittest test_hybrid_sync test_sync_upstream`을 실행합니다. 주행 모델 성능과 실제 기기 동작은 별도 검증이 필요합니다.
