"""Read-only GEN4 single-sensor serial protocol from the supplied vendor demo.

This is intentionally separate from the paper's force-to-contact adapter.
It does not claim compatibility with PX-6AX-GEN3 or high-speed boards.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct
import time


READ_FUNCTION = 0xFB
RESULTANT_FORCE_ADDRESS = 0x4E52
RESULTANT_FORCE_LENGTH = 6


def lrc(frame_without_lrc: bytes) -> int:
    return (-sum(frame_without_lrc)) & 0xFF


def build_read_request(device_address: int = 1, register: int = RESULTANT_FORCE_ADDRESS,
                       length: int = RESULTANT_FORCE_LENGTH) -> bytes:
    if not 1 <= device_address <= 255 or not 0 <= register <= 0xFFFFFFFF or not 1 <= length <= 65535:
        raise ValueError("Invalid GEN4 address, register or length")
    frame = b"\x55\xaa" + struct.pack("<HBBBIH", 9, device_address, 0, READ_FUNCTION,
                                      register, length)
    return frame + bytes([lrc(frame)])


@dataclass(frozen=True)
class ReadResponse:
    device_address: int
    register: int
    data: bytes
    status: int


def parse_read_response(frame: bytes, *, device_address: int | None = None,
                        register: int | None = None, length: int | None = None) -> ReadResponse:
    frame = bytes(frame)
    if len(frame) < 15 or frame[:2] != b"\xaa\x55":
        raise ValueError("Missing GEN4 response header or short frame")
    declared_frame_length = int.from_bytes(frame[2:4], "little")
    reported_length = int.from_bytes(frame[11:13], "little")
    if len(frame) != 15 + reported_length or declared_frame_length != 10 + reported_length:
        raise ValueError("GEN4 response length mismatch")
    if lrc(frame[:-1]) != frame[-1]:
        raise ValueError("GEN4 response LRC mismatch")
    addr, reserved, function = frame[4:7]
    start = int.from_bytes(frame[7:11], "little")
    status = frame[13]
    if reserved != 0 or function != READ_FUNCTION or status != 0:
        raise ValueError("GEN4 response function, reserved field or status is invalid")
    if device_address is not None and addr != device_address:
        raise ValueError("GEN4 response device address mismatch")
    if register is not None and start != register:
        raise ValueError("GEN4 response register mismatch")
    if length is not None and reported_length != length:
        raise ValueError("GEN4 response data length mismatch")
    return ReadResponse(addr, start, frame[14:-1], status)


def decode_resultant_force(data: bytes) -> tuple[float, float, float]:
    if len(data) != 6:
        raise ValueError("GEN4 resultant force must contain six bytes")
    return tuple(value * 0.05 for value in struct.unpack("<hhh", data))


def read_resultant_force(port: str, *, device_address: int = 1, timeout_s: float = 0.5):
    """Send one read request on a GEN4 single-sensor USB serial adapter."""
    import serial

    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    request = build_read_request(device_address)
    deadline = time.monotonic() + timeout_s
    with serial.Serial(port=port, baudrate=921600, bytesize=8, parity="N", stopbits=1,
                       timeout=0.05, write_timeout=0.1) as connection:
        connection.reset_input_buffer()
        connection.write(request)
        buffer = bytearray()
        while time.monotonic() < deadline:
            chunk = connection.read(64)
            buffer.extend(chunk)
            start = buffer.find(b"\xaa\x55")
            if start < 0:
                if len(buffer) > 1:
                    del buffer[:-1]
                continue
            if start:
                del buffer[:start]
            if len(buffer) < 4:
                continue
            declared_length = int.from_bytes(buffer[2:4], "little")
            if declared_length != 10 + RESULTANT_FORCE_LENGTH:
                raise ValueError("Unexpected GEN4 frame length")
            if len(buffer) < 13:
                continue
            data_length = int.from_bytes(buffer[11:13], "little")
            if data_length != RESULTANT_FORCE_LENGTH:
                raise ValueError("Unexpected GEN4 resultant-force payload length")
            total = 15 + data_length
            if len(buffer) >= total:
                raw = bytes(buffer[:total])
                response = parse_read_response(raw, device_address=device_address,
                                               register=RESULTANT_FORCE_ADDRESS,
                                               length=RESULTANT_FORCE_LENGTH)
                return decode_resultant_force(response.data), raw
    raise TimeoutError("No complete GEN4 resultant-force response received")
