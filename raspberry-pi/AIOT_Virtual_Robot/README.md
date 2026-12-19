# Raspberry Pi 배포 구조

이 폴더의 내용은 개발 채팅에서 확인된 Pi의 `~/AIOT_Virtual_Robot/` 레이아웃을 기준으로 구성했습니다.

```text
AIOT_Virtual_Robot/
├── .venv/                 # Python 3.11.18로 생성
├── requirements-pi.txt
├── device/
│   ├── control_workspace.py
│   ├── direction_control.py
│   ├── finger_pose.py
│   ├── gesture_recognition.py
│   ├── move_stabilization.py
│   ├── path_drawing.py
│   ├── gesture_wire.py
│   ├── tas_sender.py
│   └── models/gesture_recognizer.task
├── ncube/                 # 강의 nCube:Thyme의 복제본과 프로젝트 통신 변경
└── logs/                  # 로그 옵션으로 실행하면 생성
```

처음 옮긴 Python 모듈 6개는 Pi 이식용 보관본과 Windows 원본이 바이트 단위로 같습니다. 송신에 추가한 2개는 STEP 6 배포 ZIP 원본과 바이트 단위로 같습니다. 모델은 Pi 복사 당시의 SHA-256 기록과 일치합니다. nCube는 채팅에서 복사한 파일 15개를 강의 사본에서 가져왔으며, 기록에 남은 로컬 TCP 바인딩 및 TAS 응답 처리로 복원했습니다. Pi의 현재 파일을 다시 읽어 직접 대조하지 못했으므로 현장 편집이나 전체 `uv pip freeze` 결과까지 동일하다고 확인한 범위는 아닙니다.

## 환경 준비

Pi의 `~/AIOT_Virtual_Robot`에 이 폴더 내용을 배치합니다. 배포 당시 Python은 3.11.18, Node.js는 24.24.0, nCube 패키지 버전은 2.3.0, npm 잠금 파일 형식은 3이었습니다. 원래 의존성 설치 방식과 실행 위치를 사용합니다.

```bash
cd ~/AIOT_Virtual_Robot
uv venv --python 3.11.18 .venv
source .venv/bin/activate
uv pip install -r requirements-pi.txt
cd ncube
npm ci
```

## 실제 실행에 사용한 두 터미널

**터미널 1 · nCube:Thyme**

Windows의 Mobius를 먼저 실행한 뒤 Windows LAN 주소와 등록된 Origin을 지정합니다.

```bash
cd ~/AIOT_Virtual_Robot/ncube
export MOBIUS_HOST='<Windows Mobius LAN IP>'
export MOBIUS_ORIGIN='<등록한 Origin>'
node thyme.js
```

TCP TAS는 Pi 내부의 `127.0.0.1:3105`에서 수신합니다. Mobius의 `/Mobius/aiot_virtual_robot/telemetry`에 저장한 결과 코드가 `2001`이면, nCube는 프레임을 보냈던 소켓으로 응답합니다.

**터미널 2 · 카메라와 송신기**

```bash
cd ~/AIOT_Virtual_Robot
source .venv/bin/activate
python -m device.tas_sender --device-id pi5 --camera 0 --backend v4l2 \
  --width 640 --height 480 --tas-host 127.0.0.1 --tas-port 3105 --send-hz 10
```

Pi에서 카메라 영상과 인식 결과를 직접 보려면 마지막에 `--display`를 추가합니다. Pi에서 Windows로는 영상 대신 인식 결과와 손 특징점을 전송합니다.

## nCube 출처

[IoTKETI nCube:Thyme](https://github.com/IoTKETI/nCube-Thyme-Nodejs)의 강의용 2.3.3 폴더 사본을 사용했습니다. 배포 당시 잠금 파일과 원본의 저작권 및 BSD 재배포 고지는 각 소스에 있습니다. 프로젝트 변경은 `ncube/conf.js`와 `ncube/thyme_tas.js`에 들어 있습니다.
