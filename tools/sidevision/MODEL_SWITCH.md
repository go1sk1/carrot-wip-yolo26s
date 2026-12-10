# 젯슨뷰어 주행 모델 선택

콤마 `cd210-native-research`와 젯슨뷰어를 함께 업데이트한 후 **설정 → 주행 모델 · YOLO 결합**에서 선택한다. CD210이 기본값이며 N16 Nav, Flip Flop, Light speed, Light speed 2를 선택할 수 있다. 폐기된 MD v3는 다시 노출하지 않는다.

1. 완전히 정차하고 주행보조를 해제한다. 실제 Offroad 상태에서도 선택할 수 있다.
2. 모델을 고르고 **모델 선택 저장**을 누른다. 현재 실행 모델은 바뀌지 않는다.
3. **적용하고 콤마·젯슨 재부팅**을 누른다. 양쪽 재부팅과 엔진 준비가 확인되면 완료 표시가 나온다.
4. 최초 선택 시 인터넷 연결을 유지한다. 기존 서명 검증·다운로드·TensorRT 캐시 절차를 사용하며 준비 시간이 필요하다. 주행 보조 세션은 재부팅 후 직접 시작한다.

CD210 원본 ONNX·전용 로컬 호스트 프로필, YOLO26s·YOLOP 엔진, 기존 녹화는 변경하거나 삭제하지 않는다. CD210으로 돌아갈 때도 같은 메뉴에서 선택하고 재부팅한다. NOO 지도 경로 입력을 가진 모델은 현재 목록 중 N16 Nav이며, 다른 모델을 선택했다고 경로 입력이 생기지는 않는다.

YOLO는 원본 주행 모델과 함께 관찰·녹화하고 기존 수동 트랙 보조에 사용된다. 원본 주행 모델의 출력 형식과 제어 유효성 검사를 유지한다. 주행 모델 추론이 우선이며 GPU 여유 시간에만 YOLO가 실행된다. 큰 모델에서 동일한 인식 FPS를 보장하지 않는다. 각 모델의 실제 GPU 지연·메모리·도로 주행 성능은 별도 실기 검증 대상이다.

연결 누락·오래된 차량 신호·가속페달·이동·주행보조 활성 상태에서는 변경을 거절한다. 브라우저의 속도나 상태 주장은 사용하지 않는다. 저장 후 상태가 바뀌면 재부팅 요청도 다시 거절한다. 네트워크 중단이나 한쪽 재부팅 실패를 성공으로 표시하지 않으며, 연결 후 실제 상태를 확인하여 정차 상태에서 재시도한다.

# Engineering notes (English)

- Comma owns the boot-frozen selection and a fresh vehicle gate at `/api/sidevision/model`. Writes are confined to the private USB peer. The existing Carrot Web selector uses the same admission gate. Compare-and-set boot/selection fields reject stale or concurrent requests; every change disarms the research session.
- Viewer exposes same-origin `/api/driving-model` actions. The signed fixed `mobile_setup model-reboot` helper rechecks the exclusive application lock, three seconds of fresh stopped/disengaged samples, the original cooperative source/YOLO pins, and the preserved CD210 profile. Comma rechecks original facts immediately before `DoReboot`; the helper requests Jetson reboot only after comma acknowledges.
- Pending selection cannot hot-swap a running model. The standard next-boot delivery verifies each existing official manifest or the root-registered CD210 local profile. Per-SHA model/engine caches and the CD210 preference namespace stay intact. A subsequent upstream catalog addition requires an accompanying reviewed viewer identity update.
- The SHA-verified official host bundles for all four choices have the exact same `tools/jetlink/server.py` and `third_party/jetlink/jetlink/server/session.py` hashes as CD210. No source-pin bypass, arbitrary-runtime acceptance, CUDA cold-load fallback, or change to CPU affinity is introduced. `PrimarySchedule` retains its bounded lock and optional-window policy.
- Records identify the model ID and SHA. CD210 keeps its legacy v1 fields; other models use `sidevision-driving-model-trial-v2` and never populate `published_cd210_action`. Replay and the live viewer label the recorded model, preserving old archives.
- Tests cover boot selection, all five output contracts, vehicle-state gates, concurrent taps, reboot ordering/failure, same-origin admission, model recording identity, GPU scheduling, resident reuse and full recording. Linux CPU/socket tests run on Jetson without loading another driving model or rebooting it. This is not a driving-performance validation.
