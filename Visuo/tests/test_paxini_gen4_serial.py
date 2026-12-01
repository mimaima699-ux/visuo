import struct

import pytest

from visuo.paxini_gen4_serial import (
    RESULTANT_FORCE_ADDRESS, build_read_request, decode_resultant_force,
    lrc, parse_read_response,
)


def test_request_matches_vendor_demo():
    request = build_read_request(1)
    assert request[:-1].hex(" ") == "55 aa 09 00 01 00 fb 52 4e 00 00 06 00"
    assert sum(request) % 256 == 0


def test_parse_valid_resultant_response():
    data = struct.pack("<hhh", -20, 10, 30)
    response = b"\xaa\x55" + struct.pack("<HBBBIHB", 16, 1, 0, 0xFB,
                                           RESULTANT_FORCE_ADDRESS, 6, 0) + data
    response += bytes([lrc(response)])
    parsed = parse_read_response(response, device_address=1,
                                 register=RESULTANT_FORCE_ADDRESS, length=6)
    assert decode_resultant_force(parsed.data) == (-1.0, .5, 1.5)
    with pytest.raises(ValueError, match="LRC"):
        parse_read_response(response[:-1] + b"\x00")
