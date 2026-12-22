# Jetson Orin Nano Super SSD 설치

## YOLO26s 첫 부팅 업데이트판 2026.12.22.09

**[Windows 설치 ZIP](https://github.com/go1sk1/carrot-wip-yolo26s/releases/download/ssd-2026.12.22.09/YOLO-SSD-Setup-2026.12.22.09.zip)** · [설치 방법과 문제 해결](2026.12.22.09/README.md) · [버전 및 SHA-256](2026.12.22.09/manifest.json)

01이 감지기와 뷰어 연결 프로그램 `2026.12.22.09`을 SSD 기록용 이미지에 넣습니다. 젯슨은 처음 켤 때 GitHub 채널과 파일을 확인하고 새 호환 버전이 있으면 갱신합니다. 핫스팟이나 인터넷이 연결된 유선랜을 준비하세요. 콤마 연결 없이 진행되며 검증을 마치면 뷰어가 시작됩니다. 연결 실패 시 약 30초 후 다시 시도합니다. 첫 설치 이후에는 인터넷 없이도 부팅됩니다.

**설치 시 선택한 SSD의 데이터가 모두 지워집니다.** 기존 SSD는 이 기능을 위해 다시 기록할 필요가 없습니다. 콤마와 안드로이드 앱은 별도 업데이트를 사용합니다.

[이전 첫 부팅 업데이트판 2026.12.22.07](2026.12.22.07/README.md)

---

## 이전 N16 Nav와 YOLO26s 배포판 2026.12.19.01

[Windows 설치 ZIP](https://github.com/go1sk1/carrot-wip-yolo26s/releases/download/ssd-2026.12.19.01/YOLO-SSD-Setup-2026.12.19.01.zip) · [설치 안내 및 검증 범위](2026.12.19.01/README.md) · [버전과 SHA-256](2026.12.19.01/manifest.json)

새로 설치하는 젯슨은 `carrot-jetson-1a2b3c4d`처럼 설치마다 다른 이름을 사용합니다. 기존 기기의 이름은 유지됩니다.

콤마는 [carrot-wip-hybrid](https://github.com/go1sk1/carrot-wip-yolo26s/tree/carrot-wip-hybrid) 77d4289 이상이 필요합니다. 본인 콤마와 젯슨을 USB로 직접 연결합니다. 기존 사용자의 인증 파일과 복구 기록을 복사할 필요가 없습니다. 설치 중 선택한 SSD의 모든 데이터가 지워집니다.

---

# 젯슨 분산처리 SSD 설치본 2026.12.14.32

새 SSD 설치와 복구에 사용합니다. 현재 젯슨에서 이미 이 버전을 사용 중이면 SSD 재기록을 생략하세요. SSD를 기록하면 선택한 디스크의 데이터가 모두 지워집니다.

콤마 [carrot-wip-hybrid](https://github.com/go1sk1/carrot-wip-yolo26s/tree/carrot-wip-hybrid)의 [0170596](https://github.com/go1sk1/carrot-wip-yolo26s/commit/017059628f54e95b84d6703785407f34781170c2) 또는 이 기능을 유지하는 후속 버전과 함께 사용합니다. 기본 주행 모델은 콤마에서 실행합니다. 젯슨에서는 YOLO26s와 YOLOP를 실행하고 영상을 최대 20Hz로 요청합니다. USB 연결을 위한 CD210 등록 정보는 유지합니다.

## 전체 설치 ZIP을 보유한 경우

CarrotJetsonSSD-Split-2026.12.14.32.zip을 빈 폴더에 풀고 먼저읽기.txt를 확인하세요. 01_설치준비.cmd와 02_SSD설치.cmd를 순서대로 실행합니다. 이전 설치본의 prepared.img를 섞어 쓰지 마세요.

## 12월 7일 HotspotLocked 원본 ZIP을 보유한 경우

1. [변경 파일](https://raw.githubusercontent.com/go1sk1/carrot-wip-yolo26s/jetson-updates/updates/ssd/2026.12.14.32/HotspotLocked-to-Split-2026.12.14.32.zip)을 내려받고 [SHA-256과 대상 버전](2026.12.14.32/manifest.json)을 확인합니다. 변경 파일만으로는 이미지를 만들 수 없습니다.
2. Python 3.14가 설치된 Windows PC에서 여유 공간이 45GB 이상인 드라이브에 변경 ZIP을 풀고, 새 폴더에서 PowerShell을 엽니다.
3. 아래 명령에서 원본 ZIP의 위치를 실제 경로로 바꿔 실행합니다. 원본 파일은 보존됩니다.

```powershell
py -3.14 -B .\rebuild.py "F:\CarrotSidevisionSSD-CD210-HotspotLocked-20261207.zip"
```

4. 새로 만들어진 CarrotJetsonSSD-Split-2026.12.14.32 폴더 안의 먼저읽기.txt를 확인합니다. 이미 복원한 prepared.img를 01에서 검증하고 핫스팟을 등록한 다음, 빈 SSD를 연결하고 02에서 대상을 확인합니다.

변경 파일은 전체 설치 ZIP과 동일한 40GiB 이미지를 생성합니다. --verify-only를 붙이면 디스크에 이미지를 남기지 않고 복원 결과를 검증합니다. 서명된 앱과 설치 도구 소스는 설치본의 support/source/sidevision-source.zip에 있습니다.

## 검증 범위

기본·백업 GPT와 APP·DATA 파일 시스템을 검사했습니다. 오프라인 모의 설치에서 서명된 파일 128개, 설치 중단 후 재개, USB 버전 확인, 기존 중지 설정 보존을 확인했습니다. 실제 새 SSD 기록과 최초 부팅, 차량에서의 연속 동작은 아직 검증하지 않았습니다. 기존 정상 SSD를 복구용으로 보관하세요.
