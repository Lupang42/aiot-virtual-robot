
(function () {
    "use strict";
    function read(url, headers, signal) {
        var requestHeaders = new Headers();
        headers.forEach(function (header) {
            if (header.name.toLowerCase() !== "x-m2m-ri") requestHeaders.set(header.name, header.value);
        });
        requestHeaders.set("X-M2M-RI", "freeboard-" + Date.now() + "-" + Math.random().toString(36).slice(2));
        return fetch(url, {method: "GET", headers: requestHeaders, signal: signal});
    }

    function datasource(settings, show) {
        var active = null, timer = null;
        function stop() {
            clearInterval(timer);
            var old = active;
            active = null;
            if (old) old.abort();
        }
        this.updateNow = async function () {
            if (active) return;
            var controller = new AbortController();
            active = controller;
            var timeout = setTimeout(function () { controller.abort(); }, 4000);
            try {
                var source = new URL(settings.url);
                if (source.origin !== "http://127.0.0.1:7579") throw Error("Mobius 주소 확인");
                var headers = settings.headers || [];
                var response = await read(source.href, headers, controller.signal);
                if (response.status === 404) throw Error("데이터 없음");
                if (!response.ok) throw Error("HTTP " + response.status);
                var data = await response.json();
                var cin = data["m2m:cin"];
                if (!cin || cin.con == null) throw Error("CIN 없음");
                if (settings.check_cancel) {
                    var program = typeof cin.con === "string" ? JSON.parse(cin.con) : cin.con;
                    if (program && program.approved === true && /^[a-f0-9]{32}$/.test(program.program_id)) {
                        try {
                            var cancelUrl = new URL("cancel-" + program.program_id, source);
                            var cancel = await read(cancelUrl.href, headers, controller.signal);
                            if (cancel.ok) {
                                var record = (await cancel.json())["m2m:cin"].con;
                                var status = typeof record === "string" ? JSON.parse(record) : record;
                                if (status.approved === false && status.program_id === program.program_id) {
                                    data.dashboard_program_state = "CANCELLED";
                                }
                            } else if (cancel.status !== 404) {
                                data.dashboard_program_state = "확인 불가";
                            }
                        } catch (error) {
                            data.dashboard_program_state = "확인 불가";
                        }
                    }
                }
                if (active === controller) show(data);
            } catch (error) {
                if (active === controller) show({dashboard_error:
                    error.name === "AbortError" ? "조회 지연" :
                    error instanceof TypeError ? "연결 대기" : error.message});
            } finally {
                clearTimeout(timeout);
                if (active === controller) active = null;
            }
        };
        this.onDispose = stop;
        var self = this;
        function start() {
            timer = setInterval(self.updateNow, Math.max(1, Number(settings.refresh) || 2) * 1000);
            self.updateNow();
        }
        this.onSettingsChanged = function (value) {
            stop();
            settings = value;
            start();
        };
        start();
    }

    freeboard.loadDatasourcePlugin({
        type_name: "aiot_mobius_http",
        display_name: "Mobius HTTP (Local)",
        settings: [
            {name: "url", display_name: "Latest CIN URL", type: "text"},
            {name: "refresh", display_name: "Refresh Every", type: "number", suffix: "seconds"},
            {name: "headers", display_name: "Headers", type: "array", settings: [
                {name: "name", display_name: "Name", type: "text"},
                {name: "value", display_name: "Value", type: "text"}
            ]},
            {name: "check_cancel", display_name: "Check program cancellation", type: "boolean"}
        ],
        newInstance: function (settings, created, show) { created(new datasource(settings, show)); }
    });
}());
