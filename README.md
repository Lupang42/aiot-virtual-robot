# 손동작 인식 기반 AIoT 가상 로봇 작업 재현 시스템

Raspberry Pi 5의 USB 카메라에서 손동작을 인식하고, Mobius를 거쳐 Windows의 Minecraft 물류 로봇을 제어합니다. 검지로 이동을 시연하고 상자를 옮기면 승인한 작업을 저장하고 반복 실행할 수 있습니다.

```text
Raspberry Pi 5 · USB 카메라
  MediaPipe → TCP TAS 127.0.0.1:3105 → nCube:Thyme
                                        ↓ HTTP 7579
Windows · Mobius → Windows 제어기 → RaspberryJuice → Minecraft
          └─────── Freeboard · 리소스 브라우저
```

## 실제 실행 환경에 따른 소스 구성

| 저장소 경로 | 실행 환경과 역할 |
| --- | --- |
| [raspberry-pi/AIOT_Virtual_Robot](raspberry-pi/AIOT_Virtual_Robot/) | Pi에서 사용한 프로젝트 폴더 구조. `device`의 인식·송신 소스 8개, MediaPipe 모델, `ncube` 소스와 패키지 잠금 파일 |
| [windows/AIoT_Virtual_Robot](windows/AIoT_Virtual_Robot/) | Mobius 수신, AIoT Camera, Minecraft 경로·컨베이어 제어, 승인 작업 기록 및 재생, 테스트 |
| [windows/Mobius](windows/Mobius/) | 실제 Windows Mobius 설치본에 적용한 두 가지 변경 패치와 리소스 설정 |
| [windows/Freeboard](windows/Freeboard/) | 실제 대시보드 JSON과 내장 데이터 소스 플러그인 |
| [windows/minecraft_server](windows/minecraft_server/) | 작업장에서 사용한 Minecraft와 RaspberryJuice 설정 예시 |

## 실행 순서

1. Windows에서 MySQL, Mosquitto 및 Mobius를 시작합니다. Mobius의 프로젝트 리소스 이름은 `aiot_virtual_robot`입니다.
2. Pi의 `~/AIOT_Virtual_Robot/ncube`에서 `node thyme.js`를 실행합니다. Pi의 별도 터미널에서 프로젝트 가상환경을 활성화하고 `python -m device.tas_sender`를 실행합니다.
3. Windows에서 `python -m minecraft.manual_control`로 서버와 작업장을 엽니다. Minecraft 클라이언트에서 접속하고 제어 터미널에 `SET_VIEW TOP`과 `MOBIUS`를 입력합니다.
4. Freeboard에서 제공한 JSON을 불러오고 각 데이터 소스의 Mobius Origin을 입력합니다.

각 폴더의 README에 의존성, 명령어, 보관한 범위와 실제 배포 기록의 대조 기준을 정리했습니다. 공개용 설정에서 설치 장치의 IP와 인증 정보는 실행 환경에서 지정합니다. 가상환경, 의존성 설치 디렉터리, 원본 실측 로그, 기존 서버 월드와 게임 서버 JAR는 실행 환경에서 관리합니다.
