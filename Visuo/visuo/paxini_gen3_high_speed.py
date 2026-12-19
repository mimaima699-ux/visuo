"""Read-only PX-6AX GEN3 high-speed communication board protocol.

The high-speed board uses a compact request/response UART frame.  This module
does not enable auto-push, calibrate sensors, write registers, or enter OTA
mode; it only reads metadata and force data.
"""

from __future__ import annotations

from dataclasses import dataclass
import time


REQUEST_HEAD = b"\x55\xaa"
RESPONSE_HEAD = b"\xaa\x55"
READ_FUNCTION = 0x03
DEFAULT_BAUDRATE = 921600

REG_VERSION = 0x0000
REG_ACTIVE_MODULES = 0x0010
REG_DATA_TYPE = 0x0016
REG_POINT_COUNTS = 0x0030
REG_RESULTANT_FORCE_BASE = 0x0500
REG_DISTRIBUTED_FORCE_BASE = 0x1000
MODULE_COUNT = 28
RESULTANT_FORCE_BYTES = 6
DISTRIBUTED_POINT_BYTES = 3
FINGER_MODULE_COUNT = 20
FINGER_MODULE_WINDOW_BYTES = 0x200

MODULE_NAMES = (
    "Thumb-Proximal", "Thumb-Middle", "Thumb-Tip", "Thumb-Nail",
    "Index-Proximal", "Index-Middle", "Index-Tip", "Index-Nail",
    "Middle-Proximal", "Middle-Middle", "Middle-Tip", "Middle-Nail",
    "Ring-Proximal", "Ring-Middle", "Ring-Tip", "Ring-Nail",
    "Little-Proximal", "Little-Middle", "Little-Tip", "Little-Nail",
    "Palm-1", "Palm-2", "Palm-3", "Palm-4",
    "Palm-5", "Palm-6", "Palm-7", "Palm-8",
)


def lrc(frame_without_lrc: bytes) -> int:
    """Return the two's-complement low-byte checksum."""
    return (-sum(frame_without_lrc)) & 0xFF


def build_read_request(register: int, length: int) -> bytes:
    """Build a high-speed board read request."""
    if not 0 <= register <= 0xFFFF:
        raise ValueError("register must fit uint16")
    if not 1 <= length <= 0xFFFF:
        raise ValueError("length must be in 1..65535")
    frame = REQUEST_HEAD + bytes((0x00, READ_FUNCTION))
    frame += int(register).to_bytes(2, "little")
    frame += int(length).to_bytes(2, "little")
    return frame + bytes((lrc(frame),))


@dataclass(frozen=True)
class RegisterResponse:
    register: int
    data: bytes
    function: int = READ_FUNCTION


def parse_read_response(
    frame: bytes, *, register: int | None = None, length: int | None = None
) -> RegisterResponse:
    """Validate and decode one high-speed board response frame."""
    frame = bytes(frame)
    if len(frame) < 9 or frame[:2] != RESPONSE_HEAD:
        raise ValueError("missing GEN3 high-speed response header or short frame")
    if frame[2] != 0:
        raise ValueError("GEN3 high-speed response reserved byte is invalid")
    function = frame[3]
    if function & 0x80:
        raise ValueError(f"GEN3 high-speed device error 0x{function & 0x7F:02x}")
    if function != READ_FUNCTION:
        raise ValueError(f"unexpected GEN3 high-speed function 0x{function:02x}")
    start = int.from_bytes(frame[4:6], "little")
    reported_length = int.from_bytes(frame[6:8], "little")
    expected = 9 + reported_length
    if len(frame) != expected:
        raise ValueError("GEN3 high-speed response length mismatch")
    if lrc(frame[:-1]) != frame[-1]:
        raise ValueError("GEN3 high-speed response LRC mismatch")
    if register is not None and start != register:
        raise ValueError("GEN3 high-speed response register mismatch")
    if length is not None and reported_length != length:
        raise ValueError("GEN3 high-speed response data length mismatch")
    return RegisterResponse(start, frame[8:-1], function)


def active_module_indices(bitmap: bytes) -> tuple[int, ...]:
    """Decode the four-byte active-module bitmap."""
    if len(bitmap) != 4:
        raise ValueError("active module bitmap must contain four bytes")
    if bitmap[3] & 0xF0:
        raise ValueError("active module bitmap has reserved bits set")
    return tuple(
        index
        for index in range(MODULE_COUNT)
        if bitmap[index // 8] & (1 << (index % 8))
    )


def decode_resultant_force(data: bytes) -> tuple[float, float, float]:
    """Decode one GEN3 six-byte resultant-force record in newtons.

    The vendor GEN3 host program uses the low byte of each axis: Fx and Fy are
    signed int8 values, Fz is unsigned, with a scale of 0.1 N per count.
    """
    if len(data) != RESULTANT_FORCE_BYTES:
        raise ValueError("GEN3 resultant force must contain six bytes")
    fx = data[0] - 256 if data[0] >= 128 else data[0]
    fy = data[2] - 256 if data[2] >= 128 else data[2]
    return (0.1 * fx, 0.1 * fy, 0.1 * data[4])


def decode_distributed_forces(data: bytes, point_count: int) -> list[tuple[float, float, float]]:
    """Decode GEN3 taxel triples as signed Fx/Fy and unsigned Fz, in newtons."""
    if point_count < 0 or len(data) != point_count * DISTRIBUTED_POINT_BYTES:
        raise ValueError("GEN3 distributed-force length does not match point count")
    points = []
    for offset in range(0, len(data), DISTRIBUTED_POINT_BYTES):
        fx, fy, fz = data[offset:offset + DISTRIBUTED_POINT_BYTES]
        points.append((0.1 * (fx - 256 if fx >= 128 else fx),
                       0.1 * (fy - 256 if fy >= 128 else fy), 0.1 * fz))
    return points


@dataclass(frozen=True)
class ModuleForce:
    index: int
    name: str
    point_count: int
    force_n: tuple[float, float, float]
    raw_response_hex: str


class Gen3HighSpeedBoard:
    """Read-only client for a GEN3 high-speed communication board."""

    def __init__(self, port: str, *, baudrate: int = DEFAULT_BAUDRATE,
                 timeout_s: float = 1.0):
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self.port = port
        self.baudrate = baudrate
        self.timeout_s = timeout_s

    def _read_frame(self, register: int, length: int) -> tuple[RegisterResponse, bytes]:
        import serial

        request = build_read_request(register, length)
        deadline = time.monotonic() + self.timeout_s
        with serial.Serial(
            self.port, self.baudrate, bytesize=8, parity="N", stopbits=1,
            timeout=0.05, write_timeout=0.2, inter_byte_timeout=0.002,
        ) as connection:
            connection.reset_input_buffer()
            connection.write(request)
            buffer = bytearray()
            while time.monotonic() < deadline:
                # Read the header, then exactly the advertised frame remainder.
                # read(256) waits for its 50 ms timeout even when a complete
                # short response (or the final short block) has already arrived.
                needed = (8-len(buffer) if len(buffer) < 8 else
                          9+int.from_bytes(buffer[6:8], 'little')-len(buffer))
                chunk = connection.read(needed)
                if chunk:
                    buffer.extend(chunk)
                start = buffer.find(RESPONSE_HEAD)
                if start < 0:
                    if len(buffer) > 1:
                        del buffer[:-1]
                    continue
                if start:
                    del buffer[:start]
                if len(buffer) < 8:
                    continue
                response_length = int.from_bytes(buffer[6:8], "little")
                total = 9 + response_length
                if len(buffer) < total:
                    continue
                raw = bytes(buffer[:total])
                return parse_read_response(raw, register=register, length=length), raw
        raise TimeoutError(
            f"no complete GEN3 high-speed response on {self.port} "
            f"within {self.timeout_s:.3f}s"
        )

    def read_register(self, register: int, length: int) -> bytes:
        response, _ = self._read_frame(register, length)
        return response.data

    def read_distributed_forces(
        self, module_index: int, point_count: int
    ) -> list[tuple[float, float, float]]:
        """Read one finger module's distributed-force register window."""
        if not 0 <= module_index < FINGER_MODULE_COUNT:
            raise ValueError("distributed-force read supports finger modules 0..19")
        byte_count = point_count * DISTRIBUTED_POINT_BYTES
        if point_count <= 0 or byte_count > FINGER_MODULE_WINDOW_BYTES:
            raise ValueError("point count exceeds the finger-module register window")
        register = REG_DISTRIBUTED_FORCE_BASE + module_index * FINGER_MODULE_WINDOW_BYTES
        return decode_distributed_forces(self.read_register(register, byte_count), point_count)

    def read_snapshot(self, *, distributed: bool = False) -> dict:
        """Read metadata, resultant forces, and optionally taxel forces."""
        version = self.read_register(REG_VERSION, 15).decode("ascii", errors="replace").rstrip("\x00 ")
        active = active_module_indices(self.read_register(REG_ACTIVE_MODULES, 4))
        data_type = self.read_register(REG_DATA_TYPE, 1)[0]
        raw_counts = self.read_register(REG_POINT_COUNTS, MODULE_COUNT * 2)
        if len(raw_counts) != MODULE_COUNT * 2:
            raise ValueError("GEN3 point-count response must contain 56 bytes")
        point_counts = tuple(
            int.from_bytes(raw_counts[2 * i:2 * i + 2], "little")
            for i in range(MODULE_COUNT)
        )
        modules = []
        for index in active:
            register = REG_RESULTANT_FORCE_BASE + index * RESULTANT_FORCE_BYTES
            response, raw = self._read_frame(register, RESULTANT_FORCE_BYTES)
            modules.append(ModuleForce(
                index=index,
                name=MODULE_NAMES[index],
                point_count=point_counts[index],
                force_n=decode_resultant_force(response.data),
                raw_response_hex=raw.hex(" "),
            ))
        snapshot = {
            "protocol": "GEN3-high-speed-uart",
            "port": self.port,
            "baudrate": self.baudrate,
            "firmware": version,
            "active_modules": list(active),
            "data_type": data_type,
            "modules": [
                {
                    "index": item.index,
                    "name": item.name,
                    "point_count": item.point_count,
                    "resultant_force_n": list(item.force_n),
                    "normal_force_n": item.force_n[2],
                    "raw_response_hex": item.raw_response_hex,
                }
                for item in modules
            ],
            "normal_force_n": [item.force_n[2] for item in modules],
            "module_indices": list(active),
        }
        if distributed:
            for module in snapshot["modules"]:
                points = self.read_distributed_forces(module["index"], module["point_count"])
                module["distributed_force_n"] = [list(point) for point in points]
                module["distributed_normal_sum_n"] = sum(point[2] for point in points)
        return snapshot
