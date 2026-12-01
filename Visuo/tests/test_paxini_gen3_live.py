import json
import threading
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen

from visuo.paxini_gen3_high_speed import REG_RESULTANT_FORCE_BASE, RESULTANT_FORCE_BYTES
from visuo.paxini_gen3_live import BASELINE_FRAMES, Gen3LiveMonitor, INDEX_HTML, make_handler


class FakeBoard:
    port = "COM5"

    def __init__(self):
        self.calls = []
        self.normal_force_n = {13: [0.6, 0.5], 17: [0.0, 0.0]}
        self.resultant_payload = bytes((1, 0, 255, 0, 2, 0))
        self.shear17 = 0.0

    def read_snapshot(self):
        self.calls.append(("metadata",))
        return {
            "protocol": "GEN3-high-speed-uart", "module_indices": [13, 17],
            "modules": [
                {"index": 13, "name": "Ring-Middle", "point_count": 2},
                {"index": 17, "name": "Little-Middle", "point_count": 2},
            ],
        }

    def read_register(self, register, length):
        self.calls.append(("register", register, length))
        assert length == RESULTANT_FORCE_BYTES
        assert register in (REG_RESULTANT_FORCE_BASE + 13 * length,
                            REG_RESULTANT_FORCE_BASE + 17 * length)
        return self.resultant_payload

    def read_distributed_forces(self, index, count):
        self.calls.append(("distributed", index, count))
        assert count == 2
        points = [(0.0, 0.0, value) for value in self.normal_force_n[index]]
        if index == 17:
            points[0] = (0.0, self.shear17, points[0][2])
        return points


def test_monitor_detects_one_count_change_and_debounces_release():
    board = FakeBoard()
    monitor = Gen3LiveMonitor(board)
    first = monitor.poll_once()
    assert first["modules"]["13"]["taxel_fz_n"] == [0.6, 0.5]
    assert first["modules"]["13"]["taxel_fz_sum_n"] == 1.1
    assert first["modules"]["13"]["resultant_force_n"] == [0.1, -0.1, 0.2]
    assert first["modules"]["13"]["contact"] == 1
    for _ in range(BASELINE_FRAMES - 1):
        monitor.poll_once()
    assert monitor.set_baseline()
    assert monitor.poll_once()["modules"]["17"]["contact"] == 0
    board.shear17 = -0.1
    touch = monitor.poll_once()["modules"]["17"]
    assert touch["taxel_fz_sum_n"] == 0
    assert touch["contact"] == 1
    assert touch["contact_signal_n"] == 0.1
    assert touch["contact_signal_source"] == "测点 1 Fy"
    assert touch["taxel_change_n"] == [0.1, 0.0]
    event = touch["last_contact"]
    board.shear17 = 0.0
    assert monitor.poll_once()["modules"]["17"]["contact"] == 1
    released = monitor.poll_once()["modules"]["17"]
    assert released["contact"] == 0
    assert released["last_contact"] == event
    board.resultant_payload = bytes((0, 0, 255, 0, 2, 0))
    touch = monitor.poll_once()["modules"]["17"]
    assert touch["contact"] == 1
    assert touch["contact_signal_source"] == "合力 Fx"
    assert touch["taxel_change_n"] == [0.0, 0.0]
    state = monitor.state()
    assert state["status"] == "live"
    assert state["sequence"] == BASELINE_FRAMES + 5
    assert len(state["history"]) == 5
    assert board.calls.count(("metadata",)) == 1
    assert len(board.calls) == 1 + 4 * (BASELINE_FRAMES + 5)


def test_monitor_reports_serial_failure_and_retries_metadata():
    class FailingBoard(FakeBoard):
        def __init__(self):
            super().__init__()
            self.fail = True

        def read_snapshot(self):
            if self.fail:
                raise OSError("COM5 is busy")
            return super().read_snapshot()

    board = FailingBoard()
    monitor = Gen3LiveMonitor(board)
    monitor.poll_safely()
    assert monitor.state()["status"] == "error"
    assert "COM5 is busy" in monitor.state()["error"]
    assert monitor.state()["sample"] is None
    board.fail = False
    monitor.poll_safely()
    assert monitor.state()["status"] == "live"
    assert monitor.state()["error"] is None


def test_monitor_rejects_saturated_taxels_before_contact_detection():
    board = FakeBoard()
    monitor = Gen3LiveMonitor(board)
    monitor.poll_once()
    board.normal_force_n[17] = [25.5, 25.5]

    monitor.poll_safely()

    state = monitor.state()
    assert state["status"] == "error"
    assert "module 17 taxel Fz values are all saturated" in state["error"]
    assert state["sample"] is None
    assert state["history"] == []
    assert state["sequence"] == 1


def test_http_serves_cached_state_without_reading_board():
    board = FakeBoard()
    monitor = Gen3LiveMonitor(board)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(monitor))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        with urlopen(base + "/api/state", timeout=2) as response:
            state = json.load(response)
            assert response.headers["Cache-Control"] == "no-store"
        assert state["status"] == "connecting"
        assert state["module_indices"] == [13, 17]
        with urlopen(base + "/", timeout=2) as response:
            page = response.read().decode("utf-8")
        assert page == INDEX_HTML
        assert "非物理布局" in page
        assert "采样错误" in page
        assert board.calls == []
        for _ in range(BASELINE_FRAMES):
            monitor.poll_once()
        calls = board.calls.copy()
        request = Request(base + "/api/zero", method="POST", headers={"X-Set-Baseline": "1"})
        with urlopen(request, timeout=2) as response:
            assert response.status == 204
        with urlopen(base + "/api/state", timeout=2) as response:
            assert json.load(response)["zeroed"] is True
        assert board.calls == calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
