import pytest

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
