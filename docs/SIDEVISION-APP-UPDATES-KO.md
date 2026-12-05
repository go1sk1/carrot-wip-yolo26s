# 설치된 젯슨 프로그램 업데이트

젯슨에는 모니터가 필요 없습니다. 같은 Wi-Fi에서 휴대폰으로 여는 객체인식 화면 상단에 업데이트 알림을 표시합니다.

## 기존 SSD 사용자는 최초 한 번만 추가 설치

`Jetson-Update-Setup-20261203.zip` 전체를 PC에 압축 해제한 뒤 `00_업데이트기능추가.cmd`를 실행합니다. 젯슨과 PC는 같은 공유기 또는 핫스팟에 연결하고, 콤마는 정차·주행보조 해제 상태여야 합니다.

설치에 사용했던 PC라면 `%LOCALAPPDATA%/CarrotSidevisionSSD/device/pc-key`와 `known_hosts`를 사용합니다. 다른 PC에서는 해당 젯슨에 등록된 자신의 SSH 키가 필요합니다. 개발자의 개인키나 다른 사용자의 키를 공유하지 마세요.

젯슨 IP를 입력하면 기존 설치와 정차 상태를 확인하고 업데이트 기능을 추가합니다. SSD를 다시 기록하지 않습니다. 이미 설치한 뒤 같은 파일을 다시 실행하면 최초 배포 버전으로 돌아갈 수 있습니다. 더 최신 버전을 설치한 기기에서는 웹 화면의 복구 기능을 사용하세요.

## 휴대폰에서 확인하고 적용

1. 같은 Wi-Fi에서 `http://젯슨IP:8787/`을 엽니다. 접속코드는 없습니다.
2. 화면 상단에서 설치 버전과 새 버전 여부를 확인합니다. `새 버전 확인`으로 직접 확인할 수도 있습니다.
3. 새 버전이 있으면 `정차 후 업데이트`를 누릅니다. 콤마가 정차·주행보조 해제 상태임을 확인한 경우에만 적용합니다.
4. 인식 화면이 잠시 재연결된 뒤 새 버전으로 돌아옵니다. 서명과 파일 무결성, 인식 준비 및 화면 응답 확인에 실패하면 이전 프로그램을 복원합니다.

인식 서비스가 켜질 때와 이후 6시간 간격으로 새 버전을 확인합니다. 자동으로 프로그램을 적용하지 않습니다. 휴대폰 브라우저를 열었을 때 보는 알림이며, 브라우저가 닫힌 상태의 Android 푸시 알림은 아닙니다. 인터넷 연결이 없어도 이미 설치한 객체인식 화면은 계속 사용할 수 있습니다.

## 업데이트 범위와 복구

객체인식 관측 프로그램, 병행 판단 기록 코드, Wi-Fi 화면을 갱신합니다. 모델 가중치·Python 라이브러리 변경, JetPack/L4T·펌웨어·부트로더·SSD 파티션 변경은 별도 검증된 설치 절차가 필요합니다. 기존 Carrot 제어 서비스는 재시작하지 않습니다.

개인 Wi-Fi 설정, 모델과 TensorRT 엔진, 수집 영상·주행 기록, 접속키와 Google Drive 설정은 유지합니다. 프로그램은 DATA 영역의 `app-updater/releases/버전`에 따로 저장하고 이전 버전을 보존합니다. 기존 `tools` 소스도 복구용으로 보존합니다.

`이전 버전 복구` 버튼은 직전 프로그램으로 돌아갑니다. 최초 설치 이전 버전까지 복구하면 그 버전에는 업데이트 버튼이 없을 수 있습니다. 이때 PC에서 `00_업데이트기능추가.cmd`를 다시 실행해 최초 업데이트 지원 버전을 복원할 수 있습니다. 관리자 SSH에서도 다음 명령을 사용할 수 있습니다.

```bash
sudo /run/carrot-data/sidevision-learning/venv/bin/python -B /run/carrot-data/sidevision-learning/app-updater/app_updater.py status
sudo /run/carrot-data/sidevision-learning/venv/bin/python -B /run/carrot-data/sidevision-learning/app-updater/app_updater.py rollback
```

전원이 끊긴 채 업데이트가 끝나지 않았으면 다음 인식 서비스 시작 시 이전 소스를 선택합니다. 실제 전원 차단·재부팅 시험은 별도 검증이 필요합니다.

## 배포자가 새 버전을 제공하는 방법

공개 배포 채널은 `go1sk1/carrot-wip-yolo26s` 저장소의 `sidevision-updates` 브랜치입니다. `updates/channel.json`과 `updates/releases/버전.json.gz`는 Ed25519 서명을 검증한 뒤 사용합니다.

이미지를 로컬에서 수정하는 것만으로 사용자 기기에 배포되지는 않습니다. 변경한 프로그램 소스의 검증 결과와 새 버전 번호를 준비하고 `tools.sidevision.publish_app`으로 서명한 다음 공개 채널에 게시해야 합니다. 기존 버전 파일을 덮어쓰지 않고 버전과 sequence를 증가시킵니다. 서명 개인키는 배포자의 PC에만 보존합니다.

```bash
python -B -m tools.sidevision.publish_app --source 검증된_프로그램_소스폴더 --validation 검증결과.json --key 개인서명키.pem --version 새버전 --sequence 증가한정수 --notes "변경 내용" --output 배포준비폴더
```

검증결과 JSON에는 `tests_passed: true`와 배포할 각 파일의 SHA256을 담은 `files` 매핑이 있어야 합니다. 도구는 모델·개인 설정·임의 파일을 포함한 패키지를 거절합니다. 생성 파일을 검토해 공개 채널에 게시하면 사용자 화면에 새 버전 알림이 나타납니다. 이미 설치한 젯슨의 `root/tools`를 직접 고치는 방식은 새 버전 실행 경로에 반영되지 않습니다.
