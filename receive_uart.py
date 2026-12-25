#!/usr/bin/env python3
"""Receive CNNL binary activation packets from the CNN SoC UART.

Protocol expected from cnn_inference.c:
  4 bytes  magic: b'CNNL'
  1 byte   protocol version (1)
  1 byte   layer ID (1..4)
  2 bytes  reserved (zero)
  4 bytes  image index, little-endian uint32
  4 bytes  payload length, little-endian uint32
  N bytes  activation payload (DPRAM word bytes sent MSB first)
  4 bytes  CRC-32/ISO-HDLC of payload only, little-endian uint32

The receiver ignores ordinary text logs on the same UART and saves validated
payloads as .bin and .npy files.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path
from typing import Any

try:
    import numpy as np
    import serial
except ImportError as exc:  # pragma: no cover - depends on host environment
    missing = "numpy" if exc.name == "numpy" else "pyserial"
    raise SystemExit(
        f"Missing dependency: {missing}. Install with: "
        "python -m pip install numpy pyserial"
    ) from exc

MAGIC = b"CNNL"
PROTOCOL_VERSION = 1
HEADER_SIZE = 16
CRC_SIZE = 4

# Each shape matches the Python integer reference tensor layout [C, H, W].
LAYER_SPECS: dict[int, dict[str, Any]] = {
    1: {"shape": (16, 16, 16), "payload_bytes": 4096},
    2: {"shape": (32, 8, 8), "payload_bytes": 2048},
    3: {"shape": (64, 4, 4), "payload_bytes": 1024},
    4: {"shape": (64, 2, 2), "payload_bytes": 256},
}


class PacketTimeout(TimeoutError):
    """Raised when no complete packet arrives before the configured timeout."""


class CNNPacketReader:
    def __init__(self, port: serial.Serial, packet_timeout: float) -> None:
        self.port = port
        self.packet_timeout = packet_timeout
        self.buffer = bytearray()

    def _read_more(self, deadline: float) -> None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise PacketTimeout("Timed out while waiting for a CNNL packet")

        # Serial.read() uses this timeout; cap it so the overall packet deadline
        # remains effective while still reading chunks efficiently.
        self.port.timeout = min(0.25, remaining)
        chunk = self.port.read(4096)
        if chunk:
            self.buffer.extend(chunk)

    def _find_packet_magic(self, deadline: float) -> None:
        while True:
            offset = self.buffer.find(MAGIC)
            if offset >= 0:
                if offset:
                    del self.buffer[:offset]  # discard text/status output
                return

            # Keep the final three bytes because they may be the beginning of
            # MAGIC split across two serial reads.
            if len(self.buffer) > len(MAGIC) - 1:
                del self.buffer[: -(len(MAGIC) - 1)]
            self._read_more(deadline)

    def receive_packet(self) -> dict[str, Any]:
        deadline = time.monotonic() + self.packet_timeout
        self._find_packet_magic(deadline)

        while len(self.buffer) < HEADER_SIZE:
            self._read_more(deadline)

        # Header after magic: version, layer, reserved, image_index, payload_len
        version = self.buffer[4]
        layer_id = self.buffer[5]
        reserved = int.from_bytes(self.buffer[6:8], "little")
        image_index = int.from_bytes(self.buffer[8:12], "little")
        payload_length = int.from_bytes(self.buffer[12:16], "little")

        if version != PROTOCOL_VERSION:
            raise ValueError(
                f"Unsupported CNNL protocol version {version}; "
                f"expected {PROTOCOL_VERSION}"
            )
        if layer_id not in LAYER_SPECS:
            raise ValueError(f"Invalid layer ID in UART packet: {layer_id}")
        if reserved != 0:
            raise ValueError(f"Reserved header field must be zero, got {reserved}")

        expected_length = LAYER_SPECS[layer_id]["payload_bytes"]
        if payload_length != expected_length:
            raise ValueError(
                f"Layer {layer_id} payload length is {payload_length}; "
                f"expected {expected_length}"
            )

        packet_length = HEADER_SIZE + payload_length + CRC_SIZE
        while len(self.buffer) < packet_length:
            self._read_more(deadline)

        packet = bytes(self.buffer[:packet_length])
        del self.buffer[:packet_length]

        payload_start = HEADER_SIZE
        payload_end = payload_start + payload_length
        payload = packet[payload_start:payload_end]
        received_crc = int.from_bytes(packet[payload_end:payload_end + CRC_SIZE], "little")
        calculated_crc = zlib.crc32(payload) & 0xFFFFFFFF

        if received_crc != calculated_crc:
            raise ValueError(
                f"CRC mismatch for layer {layer_id}: received "
                f"0x{received_crc:08X}, calculated 0x{calculated_crc:08X}"
            )

        return {
            "layer_id": layer_id,
            "image_index": image_index,
            "payload": payload,
            "payload_length": payload_length,
            "crc32": received_crc,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Receive four CNN layer activation packets over UART."
    )
    parser.add_argument(
        "--port",
        required=True,
        help="Serial port, e.g. COM5 on Windows or /dev/ttyUSB0 on Linux",
    )
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument("--image-index", type=int, default=0)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("hardware_outputs")
    )
    parser.add_argument(
        "--packet-timeout",
        type=float,
        default=180.0,
        help="Maximum seconds to wait for each packet (default: 180)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.baudrate <= 0:
        print("ERROR: baudrate must be positive", file=sys.stderr)
        return 2
    if args.packet_timeout <= 0:
        print("ERROR: packet-timeout must be positive", file=sys.stderr)
        return 2
    if args.image_index < 0:
        print("ERROR: image-index cannot be negative", file=sys.stderr)
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    captured: dict[int, dict[str, Any]] = {}

    print(f"Opening {args.port} at {args.baudrate} baud...")
    print("Start the firmware's CNN test after this receiver is waiting.")

    try:
        with serial.Serial(
            port=args.port,
            baudrate=args.baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=0.25,
            write_timeout=2.0,
        ) as ser:
            reader = CNNPacketReader(ser, args.packet_timeout)

            while len(captured) < len(LAYER_SPECS):
                print(
                    f"Waiting for packet ({len(captured) + 1}/4); "
                    "ignoring ordinary UART text..."
                )
                packet = reader.receive_packet()
                layer_id = packet["layer_id"]

                if packet["image_index"] != args.image_index:
                    raise ValueError(
                        f"Received image index {packet['image_index']}; "
                        f"expected {args.image_index}"
                    )
                if layer_id in captured:
                    raise ValueError(f"Received duplicate packet for layer {layer_id}")

                spec = LAYER_SPECS[layer_id]
                values = np.frombuffer(packet["payload"], dtype=np.uint8)
                values = values.reshape(spec["shape"]).copy()

                bin_path = args.out_dir / f"layer{layer_id}_hardware.bin"
                npy_path = args.out_dir / f"layer{layer_id}_hardware.npy"
                bin_path.write_bytes(packet["payload"])
                np.save(npy_path, values)

                captured[layer_id] = {
                    "image_index": packet["image_index"],
                    "shape": list(spec["shape"]),
                    "dtype": "uint8",
                    "payload_bytes": packet["payload_length"],
                    "crc32": f"0x{packet['crc32']:08X}",
                    "bin_file": bin_path.name,
                    "npy_file": npy_path.name,
                }
                print(
                    f"Layer {layer_id}: received {packet['payload_length']} bytes, "
                    f"CRC OK, saved {npy_path}"
                )

    except (serial.SerialException, OSError, PacketTimeout, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print(
            f"Valid layers received before the error: {sorted(captured)}",
            file=sys.stderr,
        )
        return 1

    manifest = {
        "protocol": "CNNL",
        "protocol_version": PROTOCOL_VERSION,
        "image_index": args.image_index,
        "baudrate": args.baudrate,
        "activation_byte_order": "DPRAM word MSB first",
        "tensor_layout_assumed": "CHW",
        "layers": {str(k): captured[k] for k in sorted(captured)},
    }
    manifest_path = args.out_dir / "capture_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("\nAll four layer packets received and CRC-validated.")
    print(f"Capture directory: {args.out_dir.resolve()}")
    print(f"Manifest: {manifest_path}")
    print("Note: CHW layout and byte ordering still need confirmation against RTL/DPRAM output convention.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
