import numpy as np
import pytest

from visuo.paxini import ContactCalibration, calibrate_baseline, contact_bits


def test_baseline_and_hysteresis():
    baseline = calibrate_baseline([[.1, -.2], [.3, 0]])
    np.testing.assert_allclose(baseline, [.2, -.1])
    cfg = ContactCalibration.from_dict({
        "baseline_n": baseline,
        "positive_normal": [1, -1],
        "on_threshold_n": [.5, .5],
        "off_threshold_n": [.2, .2],
    }, count=2)
    assert contact_bits([.8, -.7], cfg) == [1, 1]
    assert contact_bits([.5, -.4], cfg, previous=[1, 1]) == [1, 1]
    assert contact_bits([.3, -.2], cfg, previous=[1, 1]) == [0, 0]


def test_invalid_thresholds_rejected():
    with pytest.raises(ValueError, match="off_threshold"):
        ContactCalibration.from_dict({"on_threshold_n": .5, "off_threshold_n": .7}, 1)
