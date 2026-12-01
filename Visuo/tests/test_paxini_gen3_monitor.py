import json

import pytest

from visuo.paxini_gen3_monitor import PHASES, record_press_sequence, record_unattended, sample_modules


class FakeBoard:
    def __init__(self):
        self.calls = []

    def read_snapshot(self):
        return {
            "protocol": "GEN3-high-speed-uart", "firmware": "test",
            "module_indices": [13, 17],
            "modules": [{"index": 13, "point_count": 1},
                        {"index": 17, "point_count": 1}],
        }

    def read_register(self, register, length):
        self.calls.append((register, length))
        if length == 6:
            return bytes((1, 0, 255, 255, 0, 0))
        if length == 3:
            return bytes((0, 0, 2))
        raise AssertionError("unexpected read")


def test_guided_monitor_records_ordered_read_only_samples(tmp_path):
    board = FakeBoard()
    ticks = iter(range(100))
    output = tmp_path / "capture.jsonl"
    count = record_press_sequence(
        board, output, phase_seconds=1, input_fn=lambda _: "",
        print_fn=lambda _: None, clock=lambda: next(ticks),
    )
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert count == len(PHASES)
    assert rows[0]["module_indices"] == [13, 17]
    assert [row["phase"] for row in rows[1:]] == [phase for phase, _ in PHASES]
    assert rows[1]["modules"]["13"]["resultant_force_n"] == [0.1, -0.1, 0.0]
    assert rows[1]["modules"]["17"]["taxel_axis_sum_n"] == [0.0, 0.0, 0.2]
    assert board.calls == [(0x054E, 6), (0x2A00, 3), (0x0566, 6), (0x3200, 3)] * count
    with pytest.raises(FileExistsError):
        record_press_sequence(board, output, phase_seconds=1, input_fn=lambda _: "",
                              print_fn=lambda _: None, clock=lambda: next(ticks))


def test_sample_modules_keeps_module_identity():
    result = sample_modules(FakeBoard(), {17: 1, 13: 1})
    assert list(result) == ["17", "13"]


def test_unattended_recorder_stops_and_preserves_samples(tmp_path):
    board = FakeBoard()
    ticks = iter(range(20))
    output = tmp_path / "unattended.jsonl"
    count = record_unattended(board, output, duration_s=4, clock=lambda: next(ticks))
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert count == 2
    assert rows[0]["module_indices"] == [13, 17]
    assert rows[1]["elapsed_s"] == 2
    assert list(rows[1]["modules"]) == ["13", "17"]
    assert board.calls == [(0x054E, 6), (0x2A00, 3), (0x0566, 6), (0x3200, 3)] * 2
