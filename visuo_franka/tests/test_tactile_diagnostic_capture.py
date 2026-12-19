import json

import pytest

from tactile_core import ContactProcessor, atomic_json, validate_packet
from tactile_diagnostic_capture import SCHEMA, read_packet, validate_display_packet
from tactile_dashboard import Dashboard
from test_tactile import raw_modules


class RegisterBoard:
    def __init__(self, bad_module=None):
        self.bad_module = bad_module
        self.reads = []

    def _read_frame(self, register, length):
        from visuo.paxini_gen3_high_speed import RegisterResponse
        self.reads.append(register)
        bad = register in (0x500+self.bad_module*6, 0x1000+self.bad_module*512) if self.bad_module else False
        payload = bytes([255])*length if bad else bytes(length)
        return RegisterResponse(register, payload), b'validated-test-frame'


def diagnostic(board=None):
    base = ContactProcessor([raw_modules()]*5).baseline
    return read_packet(board or RegisterBoard(), base, 'diagnostic-test', 1), base


def test_bad_module_keeps_other_module_read_and_raw_failure_evidence():
    board = RegisterBoard(13)
    packet, _ = diagnostic(board)
    assert len(board.reads) == 4
    assert packet['status'] == 'error'
    assert set(packet['modules']) == {'17'}
    assert set(packet['module_errors']) == {'13'}
    assert packet['module_reads']['13']['raw_registers']['distributed']['payload_hex'] == 'ff'*405
    assert packet['module_reads']['17']['valid']
    # A subsequent valid read recovers in diagnostics, but still cannot control.
    board.bad_module = None
    recovered, _ = diagnostic(board)
    assert recovered['status'] == 'ready'
    assert recovered['control_eligible'] is False


def test_diagnostic_packets_are_rejected_by_motion_transport_even_when_valid():
    packet, _ = diagnostic()
    validate_display_packet(packet, packet['sample_finished_monotonic_s'])
    with pytest.raises(RuntimeError, match='未就绪'):
        validate_packet(packet, packet['sample_finished_monotonic_s'])


def test_display_rejects_partial_or_stale_diagnostic_data():
    packet, _ = diagnostic(RegisterBoard(13))
    with pytest.raises(ValueError, match='模块13'):
        validate_display_packet(packet, packet['sample_finished_monotonic_s'])
    packet, _ = diagnostic()
    with pytest.raises(ValueError, match='过期'):
        validate_display_packet(packet, packet['sample_finished_monotonic_s']+1)


def test_dashboard_diagnostic_uses_matching_comparison_and_never_opens_serial(tmp_path):
    packet, base = diagnostic()
    folder = tmp_path/'run'/'tactile'
    atomic_json(folder/'latest.json', packet)
    atomic_json(folder/'baseline.json', dict(session_id=packet['session_id'], baseline=base))
    dashboard = Dashboard(tmp_path, port='/DO_NOT_OPEN', clock=lambda:packet['sample_finished_monotonic_s'])
    dashboard.poll_once()
    state = dashboard.state()
    assert state['status'] == 'live' and state['source'] == 'diagnostic'
    assert dashboard.board is None
    broken, _ = diagnostic(RegisterBoard(13))
    broken['sequence'] = 2
    atomic_json(folder/'latest.json', broken)
    dashboard.poll_once()
    state = dashboard.state()
    assert state['status'] == 'partial'
    assert state['sample']['modules']['13'] is None
    assert state['sample']['modules']['17'] is not None
    assert '13' not in state['history'][-1]['values']
    assert dashboard.board is None


def test_dashboard_diagnostic_session_mismatch_is_not_displayed(tmp_path):
    packet, base = diagnostic()
    folder = tmp_path/'run'/'tactile'
    atomic_json(folder/'latest.json', packet)
    atomic_json(folder/'baseline.json', dict(session_id='wrong', baseline=base))
    dashboard = Dashboard(tmp_path, port='/DO_NOT_OPEN', clock=lambda:packet['sample_finished_monotonic_s'])
    dashboard.poll_once()
    assert dashboard.state()['status'] == 'error'
    assert dashboard.state()['sample'] is None
    assert dashboard.board is None


def test_reconnected_interfaces_keep_real_ids_and_cannot_authorize_motion(tmp_path):
    base = ContactProcessor([{'5': raw_modules()['13'], '9': raw_modules()['17']}]*5,
                            module_ids=(5, 9)).baseline
    board = RegisterBoard(5)
    packet = read_packet(board, base, 'new-ports', 1)
    assert packet['module_ids'] == [5, 9]
    assert set(packet['modules']) == {'9'}
    assert set(packet['module_errors']) == {'5'}
    assert board.reads == [0x500+5*6, 0x1000+5*512, 0x500+9*6, 0x1000+9*512]
    validate_display_packet(packet, packet['sample_finished_monotonic_s'], allow_partial=True)
    with pytest.raises(RuntimeError):
        validate_packet(packet, packet['sample_finished_monotonic_s'])
    folder = tmp_path/'run'/'tactile'
    atomic_json(folder/'latest.json', packet)
    atomic_json(folder/'baseline.json', dict(session_id='new-ports', baseline=base))
    dashboard = Dashboard(tmp_path, port='/DO_NOT_OPEN', clock=lambda:packet['sample_finished_monotonic_s'])
    dashboard.poll_once()
    state = dashboard.state()
    assert state['status'] == 'partial'
    assert state['sample']['module_ids'] == [5, 9]
    assert set(state['sample']['modules']) == {'5', '9'}
    assert state['sample']['modules']['5'] is None
    assert dashboard.board is None


@pytest.mark.parametrize('ids', [[5, 5], [9, 5], [5, 20], [True, 9], [5]])
def test_diagnostic_rejects_invalid_interface_ids(ids):
    packet, _ = diagnostic()
    packet['module_ids'] = ids
    with pytest.raises(ValueError):
        validate_display_packet(packet, packet['sample_finished_monotonic_s'])
