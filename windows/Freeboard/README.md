# Freeboard 대시보드

강의에서 사용한 [Freeboard](https://github.com/Freeboard/freeboard)에서 [대시보드 JSON](AIoT_Virtual_Robot_Freeboard.json)을 불러옵니다. Hand, Robot, Program 데이터 소스의 Headers에서 `X-M2M-Origin` 값을 본인의 등록 Origin으로 바꿉니다. 조회 주소는 Windows의 `http://127.0.0.1:7579`를 사용합니다.

대시보드는 Mobius의 최신 CIN을 읽습니다. 데이터 소스 플러그인은 JSON에 내장돼 있으며, 검토할 수 있도록 동일한 코드를 [JavaScript 파일](plugins/aiot_mobius_http.js)에도 둡니다.
