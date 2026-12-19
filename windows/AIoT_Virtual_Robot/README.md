# Windows 제어 프로그램

Mobius에서 Pi 입력을 수신해 Minecraft 로봇과 컨베이어를 제어하는 Windows 프로젝트입니다. 이 폴더에서 Python 가상환경을 사용합니다.

[Pi 배포 및 실행 방법](../../raspberry-pi/AIOT_Virtual_Robot/) · [Mobius 설정](../Mobius/) · [Freeboard](../Freeboard/)

## Minecraft 작업장 실행

Mobius를 실행해 둔 상태에서, PowerShell로 프로젝트 폴더를 연 뒤 실행합니다. 서버 폴더에는 사용하려는 Spigot 서버와 RaspberryJuice를 미리 준비합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-device.txt
$env:MOBIUS_ORIGIN = '<등록한 Origin>'
$serverDir = '<Minecraft 서버 폴더>'
.\.venv\Scripts\python.exe -m minecraft.manual_control --server-dir $serverDir
```

Minecraft Java에서 `localhost:25565`에 접속합니다. 서버를 실행한 PowerShell에서 `SET_VIEW TOP`을 입력하면 작업장을 위에서 볼 수 있습니다. 이어서 `MOBIUS`를 입력하면 AIoT Camera가 열립니다.

| 손동작 | 기능 |
| --- | --- |
| 새끼손가락 위 / 아래 | 제어 활성화 / 일시정지 |
| 검지 펴고 움직이기 | 검지 이동에 따른 경로 조작 |
| 주먹 / 손바닥 | 앞에 있는 상자 집기 / 로봇 앞에 놓기 |
| 엄지 위 | 첫 동작은 기록 시작, 다음 동작은 승인 및 반복 실행 |
| 엄지 아래 | 반복 중단 및 해당 저장 작업 취소 |

`Ctrl+F5`로 Mobius 작업, `Ctrl+F6`로 로컬 작업을 불러옵니다. `Ctrl+F10`은 로봇 초기화, `Ctrl+F7`은 미리보기 닫기입니다. 조작을 끝내면 서버 터미널에서 `QUIT`으로 종료합니다.

## 테스트

아래 명령은 카메라, 학습 모델 및 실제 Minecraft 서버 없이 테스트합니다. 통신 테스트는 컴퓨터 내부의 임시 포트를 사용합니다.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -m 'not model'
```

MediaPipe 모델과 별도 테스트 이미지가 필요한 추론 테스트는 `model`로 표시합니다.
