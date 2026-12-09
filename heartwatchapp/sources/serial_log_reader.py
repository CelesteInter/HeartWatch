"""
Read log lines from a USB serial device until it stops sending data.

"No more data" means one of these:
  * nothing arrives for `idle_timeout` seconds after data has started, or
  * nothing arrives at all within `first_byte_timeout` seconds (for example, the device is
    still booting or has nothing to say), or
  * the device disconnects (unplugged or reset), or
  * `max_duration` runs out (an optional hard cap), or
  * `stop_event` is set (optional; another thread asks the read to end, e.g. a
    Stop button or the app quitting). It's checked on every loop pass, about
    every 0.1 s, and the lines captured so far are returned as usual.

`idle_timeout` or `first_byte_timeout` set to None turns that timeout off:
with both None the read only ends on stop_event, max_duration or a
disconnect (the capture panel's "Keep listening").

Requires: pip install pyserial (listed in heartwatchapp/requirements.txt)
"""

from __future__ import annotations

import argparse
import threading
import time
from typing import Callable, Optional

import serial  # pyserial


def read_until_idle(
    port: str = "/dev/cu.usbmodem101",
    baudrate: int = 115200,
    idle_timeout: Optional[float] = 2.0,
    first_byte_timeout: Optional[float] = 10.0,
    max_duration: Optional[float] = None,
    on_line: Optional[Callable[[str], None]] = None,
    stop_event: Optional[threading.Event] = None,
    on_open: Optional[Callable[[], None]] = None,
) -> list[str]:
    """Collect lines from `port` until it goes quiet. Returns every line received.
    `on_open` is called once the port is open (the port is closed again
    when this returns or raises)."""
    lines: list[str] = []
    buf = bytearray()

    def flush_lines(final: bool = False) -> None:
        nonlocal buf
        while b"\n" in buf:
            raw, _, buf = buf.partition(b"\n")
            emit(raw)
        if final and buf:          # trailing text with no newline
            emit(bytes(buf))
            buf = bytearray()

    def emit(raw: bytes) -> None:
        line = raw.rstrip(b"\r").decode("utf-8", errors="replace")
        lines.append(line)
        if on_line:
            on_line(line)

    # A short read timeout keeps the loop responsive so we can check the idle timer.
    with serial.Serial(port, baudrate, timeout=0.1) as ser:
        ser.reset_input_buffer()   # drop stale bytes left over from before we opened the port
        if on_open:
            on_open()
        start = time.monotonic()
        last_rx: Optional[float] = None

        while True:
            if stop_event is not None and stop_event.is_set():
                break
            now = time.monotonic()
            if max_duration is not None and now - start >= max_duration:
                break
            if last_rx is None and first_byte_timeout is not None and now - start >= first_byte_timeout:
                break
            if last_rx is not None and idle_timeout is not None and now - last_rx >= idle_timeout:
                break

            try:
                chunk = ser.read(ser.in_waiting or 1)
            except serial.SerialException:
                break              # device unplugged or reset mid-read

            if chunk:
                last_rx = time.monotonic()
                buf.extend(chunk)
                flush_lines()

    flush_lines(final=True)
    return lines


def main() -> None:
    p = argparse.ArgumentParser(description="Read serial logs until the device goes quiet.")
    p.add_argument("--port", default="/dev/cu.usbmodem101")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--idle", type=float, default=2.0, help="seconds of silence that end the read")
    p.add_argument("--wait", type=float, default=10.0, help="max seconds to wait for the first byte")
    p.add_argument("--max", type=float, default=None, help="hard cap on total seconds")
    p.add_argument("--out", default=None, help="also save the lines to this file")
    args = p.parse_args()

    lines = read_until_idle(
        port=args.port,
        baudrate=args.baud,
        idle_timeout=args.idle,
        first_byte_timeout=args.wait,
        max_duration=args.max,
        on_line=print,
    )

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
    print(f"--- done: {len(lines)} lines ---")


if __name__ == "__main__":
    main()