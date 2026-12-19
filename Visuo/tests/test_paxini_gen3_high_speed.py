import pytest
import sys
from types import SimpleNamespace

from visuo.paxini_gen3_high_speed import (
    Gen3HighSpeedBoard,
    REG_RESULTANT_FORCE_BASE,
    decode_distributed_forces,
    active_module_indices,
    build_read_request,
    decode_resultant_force,
    lrc,
    parse_read_response,
)


def test_build_read_request_and_checksum():
    request = build_read_request(0x0030, 56)
    assert request[:-1].hex(" ") == "55 aa 00 03 30 00 38 00"
    assert sum(request) % 256 == 0


def test_parse_response_and_decode_low_bytes():
    payload = bytes((5, 0, 255, 0, 2, 0))
    body = b"\xaa\x55\x00\x03" + REG_RESULTANT_FORCE_BASE.to_bytes(2, "little")
    body += len(payload).to_bytes(2, "little") + payload
    response = body + bytes((lrc(body),))
    parsed = parse_read_response(response, register=REG_RESULTANT_FORCE_BASE, length=6)
    assert parsed.data == payload
    assert decode_resultant_force(payload) == (0.5, -0.1, 0.2)


def test_active_module_bitmap():
    bitmap = bytes((0, 0b00100000, 0b00000010, 0))
    assert active_module_indices(bitmap) == (13, 17)


def test_bad_checksum_rejected():
    payload = bytes((0, 0, 0, 0, 0, 0))
    body = bytes.fromhex("aa55000300000600") + payload
    with pytest.raises(ValueError, match="LRC"):
        parse_read_response(body + b"\x00")


def test_captured_gen3_high_speed_frames():
    version = bytes.fromhex(
        "aa55000300000f00414441505445525f465730322e3332fd"
    )
    active = bytes.fromhex("aa5500031000040000200200c8")
    counts = bytes.fromhex(
        "aa550003300038000000000000000000000000000000000000000000000000000000"
        "87000000000000008700000000000000000000000000000000000000000088"
    )
    assert parse_read_response(version, register=0, length=15).data.decode() == "ADAPTER_FW02.32"
    assert active_module_indices(parse_read_response(active, register=0x10, length=4).data) == (13, 17)
    raw_counts = parse_read_response(counts, register=0x30, length=56).data
    assert int.from_bytes(raw_counts[26:28], "little") == 135
    assert int.from_bytes(raw_counts[34:36], "little") == 135


def test_distributed_force_decoding_and_register_window():
    assert decode_distributed_forces(bytes((255, 2, 3, 4, 254, 0)), 2) == [
        (-0.1, 0.2, 0.30000000000000004), (0.4, -0.2, 0.0)
    ]
    with pytest.raises(ValueError, match="length"):
        decode_distributed_forces(b"\x00\x00", 1)

    board = Gen3HighSpeedBoard("unused")
    calls = []

    def fake_read(register, length):
        calls.append((register, length))
        return bytes(length)

    board.read_register = fake_read
    assert len(board.read_distributed_forces(13, 135)) == 135
    assert calls == [(0x2A00, 405)]
    with pytest.raises(ValueError, match="window"):
        board.read_distributed_forces(13, 171)
    with pytest.raises(ValueError, match="finger modules"):
        board.read_distributed_forces(20, 1)


@pytest.mark.parametrize('length', [6,405])
@pytest.mark.parametrize('fragmented', [False,True])
def test_serial_reads_only_remaining_frame_bytes_without_timeout_padding(monkeypatch, length, fragmented):
    register = 0x2a00 if length == 405 else 0x54e
    payload = bytes(i%256 for i in range(length))
    header = b'\xaa\x55\x00\x03'+register.to_bytes(2,'little')+length.to_bytes(2,'little')
    body = header+payload
    response = body+bytes([lrc(body)])
    class Serial:
        def __init__(self,*a,**kw):
            self.data = bytearray(response)
            self.reads = []
            self.writes = []
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def reset_input_buffer(self):pass
        def write(self, value):self.writes.append(value)
        def read(self, count):
            self.reads.append(count)
            # Asking for bytes beyond a complete frame causes the needless
            # timeout in the old implementation; fail that regression here.
            assert 0 < count <= len(self.data)
            size = min(count,3) if fragmented else count
            result = bytes(self.data[:size])
            del self.data[:size]
            return result
    port = Serial()
    monkeypatch.setitem(sys.modules,'serial',SimpleNamespace(Serial=lambda *a,**kw:port))
    result, raw = Gen3HighSpeedBoard('FAKE')._read_frame(register,length)
    assert result.data == payload and raw == response
    assert port.writes == [build_read_request(register,length)]
    assert not port.data
    if not fragmented:
        assert port.reads == [8,length+1]


@pytest.mark.parametrize('fault', ['noise','checksum','register','length','truncated'])
def test_serial_frame_reader_retains_framing_and_validation(monkeypatch, fault):
    import visuo.paxini_gen3_high_speed as driver
    register,length = 0x54e,6
    body = b'\xaa\x55\x00\x03'+(register+(fault=='register')).to_bytes(2,'little')
    payload = bytes(5 if fault=='length' else length)
    body += len(payload).to_bytes(2,'little')+payload
    response = body+bytes([lrc(body) ^ (fault=='checksum')])
    if fault == 'noise':response = b'noise'+response
    if fault == 'truncated':response = response[:-2]
    now = [100.]
    monkeypatch.setattr(driver.time,'monotonic',lambda:now[0])
    class Serial:
        def __init__(self,*a,**kw):self.data=bytearray(response)
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def reset_input_buffer(self):pass
        def write(self,_):pass
        def read(self,count):
            now[0] += .01
            result = bytes(self.data[:count]);del self.data[:count]
            return result
    monkeypatch.setitem(sys.modules,'serial',SimpleNamespace(Serial=Serial))
    board=Gen3HighSpeedBoard('FAKE',timeout_s=.2)
    if fault == 'noise':
        assert board.read_register(register,length) == bytes(length)
    else:
        with pytest.raises(TimeoutError if fault=='truncated' else ValueError):
            board.read_register(register,length)
