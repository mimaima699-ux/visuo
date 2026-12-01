import json

import pytest

from visuo.cli import main
from visuo.paxini_gen3_contacts import convert_recording, convert_snapshot


def _snapshot(a=1.2, b=0.1):
    return {
        "protocol": "GEN3-high-speed-uart", "module_indices": [13, 17],
        "modules": [
            {"index": 13, "point_count": 2, "distributed_force_n": [[0, 0, a / 2], [0, 0, a / 2]],
             "distributed_normal_sum_n": a},
            {"index": 17, "point_count": 1, "distributed_force_n": [[0, 0, b]],
             "distributed_normal_sum_n": b},
        ],
    }


def _recording(path, samples, indices=(13, 17)):
    rows = [{"type": "metadata", "protocol": "GEN3-high-speed-uart",
             "module_indices": list(indices), "point_counts": {str(index): 135 for index in indices}}]
    for i, (a, b) in enumerate(samples):
        # Reverse JSON object order deliberately: contact order follows metadata IDs.
        rows.append({"type": "sample", "elapsed_s": i * 0.1,
                     "modules": {"17": {"taxel_axis_sum_n": [0, 0, b]},
                                 "13": {"taxel_axis_sum_n": [0, 0, a]}}})
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_recording_hysteresis_debounce_and_module_order(tmp_path):
    path = tmp_path / "record.jsonl"
    _recording(path, [(0.4, 0.2), (1.5, 0.2), (0.4, 0.2),
                      (1.0, 1.2), (1.1, 1.3), (0.9, 0.9),
                      (0.5, 0.5), (0.4, 0.4), (0.4, 0.4)])
    result = convert_recording(path)
    assert result["module_indices"] == [13, 17]
    assert result["signal"] == "distributed_taxel_fz_sum_n"
    assert result["threshold_status"] == "provisional"
    assert [frame["contacts"] for frame in result["frames"]] == [
        [0, 0], [0, 0], [0, 0], [0, 0], [1, 1],
        [1, 1], [1, 1], [0, 0], [0, 0],
    ]
    assert [(event["frame_index"], event["module_index"], event["contact"])
            for event in result["events"]] == [
        (4, 13, 1), (4, 17, 1), (7, 13, 0), (7, 17, 0),
    ]
    assert result["frames"][4]["elapsed_s"] == pytest.approx(0.4)


def test_quantized_thresholds_allow_floating_point_roundoff(tmp_path):
    path = tmp_path / "record.jsonl"
    _recording(path, [(0.8 - 1e-15, 0.1), (0.8 - 1e-15, 0.1),
                      (0.5 + 1e-15, 0.1), (0.5 + 1e-15, 0.1)])
    result = convert_recording(path)
    assert [frame["contacts"][0] for frame in result["frames"]] == [0, 1, 1, 0]


def test_snapshot_requires_distributed_data_and_reports_no_temporal_debounce():
    result = convert_snapshot(_snapshot())
    assert result["contacts"] == [1, 0]
    assert result["taxel_normal_sum_n"] == pytest.approx([1.2, 0.1])
    assert result["temporal_debounce_available"] is False
    snapshot = _snapshot()
    del snapshot["modules"][0]["distributed_normal_sum_n"]
    del snapshot["modules"][0]["distributed_force_n"]
    with pytest.raises(ValueError, match="no distributed forces"):
        convert_snapshot(snapshot)


def test_rejects_module_reordering_and_bad_sample_ids(tmp_path):
    snapshot = _snapshot()
    snapshot["module_indices"] = [17, 13]
    with pytest.raises(ValueError, match="module order"):
        convert_snapshot(snapshot)
    path = tmp_path / "record.jsonl"
    _recording(path, [(0.1, 0.2)])
    with pytest.raises(ValueError, match="module order"):
        convert_recording(path, expected_module_indices=(17, 13))
    data = path.read_text(encoding="utf-8").replace('"17": {"taxel_axis_sum_n"',
                                                       '"18": {"taxel_axis_sum_n"')
    path.write_text(data, encoding="utf-8")
    with pytest.raises(ValueError, match="sample module IDs"):
        convert_recording(path)


def test_rejects_inconsistent_snapshot_sum_and_invalid_threshold(tmp_path):
    snapshot = _snapshot()
    snapshot["modules"][0]["distributed_normal_sum_n"] = 8.0
    with pytest.raises(ValueError, match="does not match taxels"):
        convert_snapshot(snapshot)
    path = tmp_path / "record.jsonl"
    _recording(path, [(0.1, 0.2)])
    with pytest.raises(ValueError, match="off_threshold_n must be below"):
        convert_recording(path, on_threshold_n=0.5, off_threshold_n=0.5)
    with pytest.raises(ValueError, match="on_frames must be a positive integer"):
        convert_recording(path, on_frames=0)


def test_cli_converts_recording_without_mutating_input(tmp_path):
    path = tmp_path / "record.jsonl"
    output = tmp_path / "contacts.json"
    _recording(path, [(0.4, 0.2), (1.2, 0.1), (1.3, 0.1)])
    original = path.read_bytes()
    main(["paxini-gen3-contact-recording", "--input", str(path), "--output", str(output)])
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["frames"][-1]["contacts"] == [1, 0]
    assert result["events"][0]["frame_index"] == 2
    assert path.read_bytes() == original


def test_cli_preserves_recording_when_output_path_matches_input(tmp_path):
    path = tmp_path / "record.jsonl"
    _recording(path, [(0.1, 0.2)])
    original = path.read_bytes()
    with pytest.raises(ValueError, match="output must differ"):
        main(["paxini-gen3-contact-recording", "--input", str(path), "--output", str(path)])
    assert path.read_bytes() == original


def test_cli_converts_snapshot(tmp_path):
    path = tmp_path / "snapshot.json"
    output = tmp_path / "contacts.json"
    path.write_text(json.dumps(_snapshot()), encoding="utf-8")
    main(["paxini-gen3-contact-snapshot", "--input", str(path), "--output", str(output)])
    assert json.loads(output.read_text(encoding="utf-8"))["contacts"] == [1, 0]
    original = path.read_bytes()
    with pytest.raises(ValueError, match="output must differ"):
        main(["paxini-gen3-contact-snapshot", "--input", str(path), "--output", str(path)])
    assert path.read_bytes() == original
