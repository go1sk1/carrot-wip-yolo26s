# 공개 SSD 첫 부팅 업데이트

이 디렉터리는 `jetson-updates`의 Windows SSD 설치판을 관리합니다. 감지기 채널이 바뀔 때마다 이미지를 다시 만들거나 공개하지 않습니다.

## 기기 동작

- `n16-first-update.timer`가 보호 저장소 준비 후 첫 부팅 작업을 예약합니다. 기존 네트워크와 USB 서비스가 자체적으로 시작할 수 있습니다. 기존 부팅 서비스의 `20-first-update.conf`는 완료 기록이 생길 때까지 감지기와 뷰어 시작을 보류합니다.
- `n16-first-update.service`는 `jetlink` 계정으로 읽기 전용 시스템의 `first_update.py`를 실행합니다. 갱신 중 문제가 생기면 systemd가 30초 후 재시도합니다. 자동 재부팅이나 주행 중 서비스 교체는 요청하지 않습니다.
- 프로그램은 고정된 공개 GitHub 경로에서 채널을 읽고, 이미 설치된 버전과 커밋이 일치하면 외부에서 소스 파일을 받지 않고 SHA-256과 파이썬 구문을 확인합니다. 최신 호환 버전이 더 높으면 해당 커밋의 소스를 받아 같은 검증을 거칩니다. 전환 직전에 채널을 한 번 더 확인합니다. 모델과 엔진은 기존 이미지의 고정 해시와 일치해야 합니다. 채널은 HTTPS를 통해 신뢰하며 별도 전자서명 형식은 없습니다.
- DATA의 `install.json`은 `current/manifest.json`을 가리킵니다. 선택한 릴리스와 설치 정보가 함께 전환됩니다. 새 버전을 다시 읽어 검증한 후 `/run/carrot-data/n16-cutin/first-update.json`을 기록합니다. 완료 파일은 최초 검증의 기록이며 이후 설치 버전은 `install.json`에 있습니다.
- 최초 작업을 마치면 원래 부팅 서비스가 시작됩니다. 다음 부팅부터는 기존 감지기 업데이트·복구 정책이 적용됩니다. 인터넷이 없으면 첫 업데이트는 완료되지 않습니다. 연결 문제는 `journalctl -u n16-first-update.service`로 확인할 수 있습니다.

## 검증과 재구성

저장소 루트에서 실행합니다. 실제 디스크나 기기에서 실행하는 명령은 없습니다. 빌드에는 Linux의 Python 3.14, e2fsprogs, gdisk, dosfstools, systemd, qemu-user-static 및 파일 기반 루프 마운트 권한이 필요합니다. 새 전용 폴더를 절대 경로 `$work`로 지정하세요. 이전 결과물은 보존하고 다음 배포에는 `first_update.py`의 `MIN_VERSION`과 `package.py`의 `VERSION`을 같은 채널 버전으로 지정합니다. 새 출력 폴더를 사용하세요.

```sh
python3 -B -m unittest discover -s tools/yolo_ssd -p 'test_first_update.py'
python3.14 -B tools/yolo_ssd/fetch.py "$work"
python3.14 -B tools/yolo_ssd/blocks.py "$work" --original
sudo unshare -mpnf --propagation private python3 -B tools/yolo_ssd/image.py "$work"
python3.14 -B tools/yolo_ssd/blocks.py "$work"
python3.14 -B tools/yolo_ssd/package.py "$work"
```

`fetch.py`는 12월 19일 공개판의 19개 조각과 채널에 지정된 ARM64 검증용 소스를 받습니다. 이미 검증한 기본 파일이 있을 때는 `--source-only`를 사용할 수 있습니다. 원본은 보관하고 새 작업 폴더의 `working.img`만 빌드에 사용하세요. `blocks.py --original`이 기본 이미지 전체를 검사합니다.

`image.py`는 APP에 첫 부팅 코드와 systemd 파일을 추가하고 배포 정보를 갱신합니다. DATA의 공개 감지기와 뷰어 연결 프로그램을 채널에 고정된 소스로 교체하고 권한과 무결성을 확인합니다. 첫 부팅 완료 기록은 만들지 않습니다. SETUP은 읽기 전용입니다. GPT, 파일시스템, 원래 부팅 파일과 모델, 빈 개인정보 영역, systemd 설정을 검사합니다. 네트워크가 분리된 ARM64 에뮬레이션에서는 메모리 사본에 채널을 적용하고 뷰어 응답을 검사합니다. 재검사는 `--verify-only`로 실행합니다.

`blocks.py`는 APP과 DATA 이외의 블록 변경을 거부합니다. `package.py`는 검증한 이전 설치기에서 Windows 구성 요소를 재사용하고 새 설치기와 변경 블록, 안내, 해시를 묶습니다. 각 빌드의 파일시스템 시각에 따라 해시가 달라지므로 같은 빌드의 파일만 사용합니다. 기본 압축본을 포함하는 ZIP은 `package.py "$work" --offline BASE_ZST OUTPUT_ZIP`으로 만듭니다. 설치 ZIP을 푼 후 내장 Python으로 `verify_kit.py SETUP_ZIP EXTRACTED_DIRECTORY OUTPUT_ZIP`을 실행해 19개 조각과 40GiB 결과를 다시 검사합니다. Windows의 모의 디스크 시험은 `updates/ssd/2026.12.19.01/verification/test_installer.ps1`에 새 설치 폴더와 빈 시험 폴더를 전달합니다.
