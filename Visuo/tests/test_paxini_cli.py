"""End-to-end file input for decoded sensor forces."""

import json

from visuo.cli import main


def test_decoded_forces_to_contacts(tmp_path):
    forces = tmp_path / "forces.json"
    calibration = tmp_path / "calibration.json"
    output = tmp_path / "contacts.json"
    forces.write_text(json.dumps({"normal_force_n": [0.8, 0.1]}), encoding="utf-8")
    calibration.write_text(json.dumps({
        "baseline_n": [0, 0], "positive_normal": [1, 1],
        "on_threshold_n": [0.5, 0.5], "off_threshold_n": [0.2, 0.2],
    }), encoding="utf-8")
    main(["paxini-contacts", "--input", str(forces), "--calibration", str(calibration),
          "--output", str(output)])
    assert json.loads(output.read_text(encoding="utf-8")) == {"contacts": [1, 0]}
