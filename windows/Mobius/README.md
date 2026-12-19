# Windows Mobius

Windows에서 강의 Mobius 설치본에 적용한 변경을 패치로 보관합니다. 아래 명령은 현재 설치본에 PATCH가 들어 있는지 먼저 확인한 뒤 적용해야 합니다. 강의 Mobius의 원래 `Mobius-master` 폴더를 기준으로 경로를 맞췄습니다.

| 패치 | 변경 범위 |
| --- | --- |
| [0001](patches/0001-post-and-http-workers.patch) | POST 통계 처리 오류 방지 및 HTTP 워커 복구 |
| [0002](patches/0002-telemetry-count-check.patch) | 로봇 telemetry 저장 후 중복 집계 간격 조절 |

Mobius 설치본 폴더에서 `git apply --check <패치 경로>`로 확인하고 `git apply <패치 경로>`를 실행합니다. 기존 MySQL과 Mosquitto를 시작한 뒤 같은 폴더에서 `node mobius.js`를 실행합니다. [Mobius 배포처](https://github.com/IoTKETI/Mobius)

| 리소스 | 용도 |
| --- | --- |
| `/Mobius/aiot_virtual_robot/telemetry` | Pi 손동작과 특징점 |
| `/Mobius/aiot_virtual_robot/programs` | 승인 작업 및 취소 기록 |
| `/Mobius/aiot_virtual_robot/robot_status` | 로봇 상태, 작업 이벤트와 반출 수량 |

Windows 수신기와 Freeboard는 `http://127.0.0.1:7579`에서 해당 리소스를 조회합니다. Pi에서는 Windows의 LAN 주소와 리소스에 접근 가능한 Origin을 사용합니다. 강의 리소스브라우저에서 `Mobius → aiot_virtual_robot` 아래의 세 컨테이너를 확인할 수 있습니다.
