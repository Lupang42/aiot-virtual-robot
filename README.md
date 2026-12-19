# 손동작 인식 기반 AIoT 가상 로봇 작업 재현 시스템

Raspberry Pi 5의 USB 카메라로 손동작을 인식하고, Minecraft의 가상 물류 작업장에서 로봇을 움직이는 프로젝트입니다. 사용자가 검지로 이동을 시연하고 상자를 옮기면, 승인한 작업을 저장해 반복 실행할 수 있습니다.

## 시스템 구성

```text
USB 카메라 → Raspberry Pi 5 · MediaPipe → nCube:Thyme → Mobius
                                                        ↓
                                              Windows 로봇 제어기
                                                        ↓
                                        Minecraft · RaspberryJuice
```

- Raspberry Pi에서 MediaPipe 추론을 수행합니다. Pi는 영상 대신 손 특징점, 제스처와 순번을 기본 10Hz로 전송합니다.
- Windows 제어기는 Mobius의 `telemetry`를 조회하고 손동작을 Minecraft의 이동·집기·놓기 명령으로 변환합니다.
- 사용자 승인 작업은 로컬 JSON과 Mobius의 `programs`에 저장합니다. 정지·복구·운반 결과는 `robot_status`에 기록합니다.
- 작업장은 위쪽 주황색 입력 벨트와 아래쪽 초록색 출력 벨트로 구성됩니다. 벨트 너비는 각각 5블록입니다.
- AIoT Camera 창에서 손 특징점과 로봇 경로를 확인할 수 있습니다. 창은 이동하거나 크기를 조절할 수 있습니다.

| 경로 | 역할 |
| --- | --- |
| `device/` | MediaPipe 인식, 손 특징점 직렬화, Pi 송신 및 Windows 수신 |
| `minecraft/` | 제스처 제어, 작업장·로봇·컨베이어, 기록·재생, 미리보기 |
| `config/minecraft_settings.json` | 작업장 크기, 좌표, 이동 및 관찰 설정 |
| `tests/` | 제스처, 통신, 운반 및 작업 재생 검증 |
| `requirements-device.txt` · `requirements-pi.txt` | Python 의존성 목록 |

## 실행 환경

Windows에 Spigot 26.3과 RaspberryJuice 플러그인이 구성된 서버 폴더 및 Mobius 서버가 필요합니다. Raspberry Pi에는 USB 카메라와 TCP TAS를 지원하는 nCube:Thyme 환경이 필요합니다. 프로젝트 기본 Mobius 경로는 `/Mobius/aiot_virtual_robot`입니다. `telemetry`, `robot_status`, `programs` 컨테이너와 해당 리소스에 접근할 수 있는 Origin을 실행 환경에 맞게 준비합니다. Minecraft 서버와 플러그인, Mobius와 nCube, 모델 파일은 각 배포처에서 준비합니다.

### 1. Raspberry Pi에서 카메라 송신기 실행

Pi 프로젝트 폴더에 Python 가상환경을 만든 뒤, 해당 환경에서 설치 가능한 AArch64 패키지로 `requirements-pi.txt`를 준비합니다. 사용 중인 MediaPipe 모델은 `device/models/gesture_recognizer.task`에 둡니다. [Google 배포 모델](https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task)

Pi에서 nCube:Thyme을 먼저 시작합니다. 별도 터미널에서 프로젝트 폴더로 이동한 뒤 다음 명령을 실행합니다.

```bash
.venv/bin/python -m device.tas_sender
```

기본 카메라는 장치 0, 기본 TCP TAS 주소는 `127.0.0.1:3105`입니다. 장치가 여러 개면 `--camera`로 선택합니다. nCube 설정에는 Windows Mobius의 LAN 주소를 지정합니다.

### 2. Windows에서 Minecraft 작업장 실행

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
