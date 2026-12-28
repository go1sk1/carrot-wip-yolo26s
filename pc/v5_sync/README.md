# PC 학습 결과를 캐롯조향보조에 보내기

Windows 사용자의 기존 K5 TurnLab 자동 수집 설정과 캐롯조향보조 0.5.0을 사용한다. 개인 가중치는 별도 비공개 모델 저장소에서 관리한다. 공개 APK, 소스, 버전 정보에는 개인 모델과 인증키를 넣지 않는다.

## 사용 방법

1. PC 로그인 중 1분마다 최신 완료 기록을 확인한다. 자동 학습은 균형 학습과 가상 비교가 끝날 때까지 기다린다. 원본, 가중치, 검증 보고서의 무결성을 대조한다.
2. 비공개 전송 설정이 있으면 콤마 연결을 시도하기 전에 모델을 암호화하고 학습 설명과 함께 서명한다. 비공개 여부와 저장소 ID를 확인하고 한 커밋에 packet.v5 하나를 올린다. 내려받아 원본과 대조한 후 학습 시각과 모델 해시로 태그를 붙인다. 요약은 비공개 저장소에서 읽을 수 있다. 영상과 주행 원본은 제외한다.
3. 콤마와 같은 Wi-Fi에서 앱의 **설정 → 학습 결과 관리 → 휴대폰 등록**을 한 번 완료한다. 이후에는 콤마와 떨어져 있어도 앱 시작 시 최신 결과를 확인한다. **GitHub 버전**에서 날짜별로 받을 수도 있다. [앱 사용법](../v5_viewer_android/README.md)에서 적용과 복구 방법을 확인한다.
4. PC가 콤마에 연결되면 기존 SSH 전송으로도 대기 결과를 보낸다. 다운로드나 수신만으로 실제 모델을 바꾸지 않는다.

## 설치 및 진단

Windows용 CPython 3.12 이상과 OpenSSH 클라이언트, 기존 자동수집.json 설정, 이 기능을 포함한 carrot-wip-hybrid가 필요하다. PowerShell에서 이 폴더로 이동한 뒤 아래 명령을 사용한다. 설치는 현재 사용자로 실행한다.

~~~powershell
$python=(Get-Command python3.exe).Source
$python=& $python -c 'import sys; print(sys.executable)'
.\install.ps1 -Python $python -Trainer E:\K5-TurnLab
Get-ScheduledTaskInfo -TaskName CarrotV5Sync
Get-Content "$env:LOCALAPPDATA\CarrotV5Sync\status.json"
~~~

비공개 경로를 처음 구성할 때는 같은 Python에 cryptography를 설치하고 인증된 Git, 전용 비공개 저장소, 콤마 연결을 준비한다. 설치 후 전용 저장소의 숫자 ID로 아래 명령을 한 번 실행한다. 기존 설치에서는 재실행할 필요가 없다.

~~~powershell
& $python -I -B .\provision.py --repo-id $repositoryId
~~~

PC의 서명키와 모델 암호키는 Windows 사용자 계정으로 보호한 publisher.dpapi에 보관한다. 콤마의 pc-cloud.json에는 검증키, 모델 암호키와 전용 읽기 키가 있다. 휴대폰에는 등록된 Android Keystore로 감싼 읽기 키와 검증키를 준다. GitHub 쓰기 권한과 모델 복호화 키는 전달하지 않는다. 설정을 지우면 기존 모델 복구에 영향이 있으므로 보존한다.

설치본의 sync.py를 같은 Python에서 --inspect로 실행하면 전송 없이 검사한다. --force는 수신 확인 캐시만 건너뛴다. 현재 선택은 바꾸지 않는다. 예약 작업을 일시 중지하려면 Disable-ScheduledTask -TaskName CarrotV5Sync, 재개하려면 Enable-ScheduledTask -TaskName CarrotV5Sync를 사용한다.

| 상태 | 의미 |
| --- | --- |
| waiting | 완료된 호환 모델을 기다리는 중 |
| github_ready | 비공개 업로드 완료, 직접 전송 재시도 대기 |
| ready | 콤마가 대기 결과를 수신하고 확인함 |
| current 또는 registered | 이미 콤마에 적용됐거나 이력에 있음 |
| older | 비공개 GitHub 또는 콤마에 더 새로운 결과가 있음 |
| retry | 전송 또는 검증에 실패함. error 항목을 확인하면 되며 다음 실행에서 다시 시도함 |

수신 확인은 마지막 전송 기록이다. 실제 현재 선택과 대기 여부는 앱을 새로고침해 확인한다. 같은 결과는 24시간 동안 중복 전송하지 않는다. 전송 시 기존 PC 자동 수집의 직접 연결과 젯슨 경유 순서를 따르며, 이미 등록된 호스트 키만 허용한다. 앱은 임의의 가중치 파일이나 경로를 전송할 수 없다.

같은 가중치로 검증을 다시 한 경우 완료 기록의 `layout`이 `folds-2`이면 비교 보고서와 분리 검증 자료 모두 각 폴더의 `folds-2`에서 읽는다. 검증 기준, 해시나 경로가 맞지 않으면 전송을 보류하며 예전 자료를 대신 사용하지 않는다. 이미 태그가 있는 모델도 비공개 저장소에 더 새로운 서명 결과가 확인되면 콤마에 직접 보내지 않는다. 이때 상태에 `sent` 대신 `checked`를 남긴다.

테스트는 이 폴더에서 python -B -m unittest discover -v로 실행한다. 가상 회차와 모의 전송만 사용한다.
