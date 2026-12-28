# PC 학습 결과를 캐롯조향보조에 보내기

K5 TurnLab 1.13.0과 함께 쓰는 Windows용 전송 도구다. 기존 학습 프로그램과 로그인 계정에 설정된 콤마 자동 수집 연결을 사용한다. PC와 콤마가 연결된 시점에 한 번 전달하면 이후에는 PC가 없어도 앱에서 검토할 수 있다. 개인 모델, 영상, 인증키를 GitHub에 올리지 않는다.

## 사용 방법

1. 학습기에서 v5 경로 학습을 완료한다. 자동 학습을 쓰는 경우 준비한 1,200코스 학습과 가상 비교까지 끝나야 한다. 단순 수집이나 PC 비교용 일반 결합 모델만으로는 새 결과가 생기지 않는다.
2. 로그인 중인 PC가 1분마다 완료 기록을 확인한다. 콤마에 연결되지 않으면 다음 실행에서 다시 시도한다. 대기 결과는 최신 한 개이며 새 결과가 도착해도 기존 적용 모델과 복구 지점은 그대로다.
3. 콤마와 같은 사설망에서 캐롯조향보조 0.3.0의 **설정 → 학습 결과 관리 → 새로고침**을 누른다. 새 PC 학습 결과의 한국 시각, 식별자와 학습 규모를 확인한다. 균형 학습의 3초 뒤 위치 오차는 PC 비교 보고서의 결합 예측 기준이다. 화살표 앞 수치는 비교 대상 모델의 값이며 현재 콤마 모델과 다를 수 있으므로 식별자를 확인한다. 실제 주행 성능을 보장하지 않는다.
4. 검토한 결과를 선택하려면 시동과 주행보조가 꺼진 상태에서 **콤마에 적용**을 누른다. 콤마 화면의 날짜와 식별자를 확인하고 60초 안에 6자리 번호를 입력한다. 등록과 기존 모델 보관이 끝나면 다음 프로세스 시작부터 사용한다. 관찰 전용 기기의 권한을 바꾸지 않는다. 기존 폐쇄코스용 조향 설정과 속도 상한을 유지한다.

## 설치 및 진단

Windows용 CPython 3.12 이상과 OpenSSH 클라이언트, 기존 자동수집.json 설정, 이 기능을 포함한 carrot-wip-hybrid가 필요하다. PowerShell에서 이 폴더로 이동한 뒤 아래 명령을 사용한다. 설치는 현재 사용자로 실행한다.

~~~powershell
$python=(Get-Command python3.exe).Source
$python=& $python -c 'import sys; print(sys.executable)'
.\install.ps1 -Python $python -Trainer E:\K5-TurnLab
Get-ScheduledTaskInfo -TaskName CarrotV5Sync
Get-Content "$env:LOCALAPPDATA\CarrotV5Sync\status.json"
~~~

설치본의 sync.py를 같은 Python에서 --inspect로 실행하면 전송 없이 검사한다. --force는 수신 확인 캐시만 건너뛴다. 현재 선택은 바꾸지 않는다. 예약 작업을 일시 중지하려면 Disable-ScheduledTask -TaskName CarrotV5Sync, 재개하려면 Enable-ScheduledTask -TaskName CarrotV5Sync를 사용한다.

| 상태 | 의미 |
| --- | --- |
| waiting | 완료된 호환 모델을 기다리는 중 |
| ready | 콤마가 대기 결과를 수신하고 확인함 |
| current 또는 registered | 이미 콤마에 적용됐거나 이력에 있음 |
| older | 더 새로운 대기 결과가 있음 |
| retry | 전송 또는 검증에 실패함. error 항목을 확인하면 되며 다음 실행에서 다시 시도함 |

수신 확인은 마지막 전송 기록이다. 실제 현재 선택과 대기 여부는 앱을 새로고침해 확인한다. 같은 결과는 24시간 동안 중복 전송하지 않는다. 전송 시 기존 PC 자동 수집의 직접 연결과 젯슨 경유 순서를 따르며, 이미 등록된 호스트 키만 허용한다. 앱은 임의의 가중치 파일이나 경로를 전송할 수 없다.

테스트는 이 폴더에서 python -B -m unittest discover -v로 실행한다. 가상 회차와 모의 전송만 사용한다.
