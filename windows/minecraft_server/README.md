# Minecraft 서버 설정

운영 환경에서는 Minecraft Java 26.3 클라이언트와 Spigot 26.3 서버, RaspberryJuice 1.12.1 플러그인을 사용했습니다. 이 디렉터리의 `.example` 파일에서 프로젝트 관련 설정을 확인할 수 있습니다. 실제 서버 폴더에 이미 구성된 파일을 편집할 때 필요한 항목만 반영합니다.

- Minecraft 서버 포트는 `25565`, 난이도는 `peaceful`입니다.
- RaspberryJuice는 포트 `4711`과 스폰 기준 `RELATIVE` 좌표를 사용합니다.
- Python 제어 프로그램이 서버 콘솔과 연결하고 작업장을 생성합니다. 로봇 작업장 설정은 [minecraft_settings.json](../AIoT_Virtual_Robot/config/minecraft_settings.json)에 있습니다.
