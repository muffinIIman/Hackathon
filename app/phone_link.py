"""Address a phone on this laptop's hotspot can open. No internet lookup."""
from __future__ import annotations

import fcntl
import io
import ipaddress
import os
import socket
import struct

_PORT = 8501


def _private_ipv4(text: str) -> bool:
    try:
        addr = ipaddress.ip_address(text)
    except ValueError:
        return False
    return addr.version == 4 and addr.is_private and not addr.is_loopback


def _iface_ipv4(name: str) -> str | None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        packed = fcntl.ioctl(
            sock.fileno(),
            0x8915,
            struct.pack("256s", name[:15].encode()),
        )
    except OSError:
        return None
    finally:
        sock.close()
    return socket.inet_ntoa(packed[20:24])


def local_ipv4() -> str:
    """A private address on this laptop, or the loopback address."""
    folder = "/sys/class/net"
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):
            if name == "lo":
                continue
            ip = _iface_ipv4(name)
            if ip and _private_ipv4(ip):
                return ip
    return "127.0.0.1"


def phone_url(ip: str | None = None, port: int = _PORT) -> str:
    """URL the phone opens. The host is this laptop, never a public name."""
    host = local_ipv4() if ip is None else str(ip)
    return "http://" + host + ":" + str(int(port))


def phone_qr_png(url: str) -> bytes:
    """QR for that URL, drawn on this laptop."""
    import segno

    code = segno.make(url, error="m")
    buffer = io.BytesIO()
    code.save(buffer, kind="png", scale=8, border=2)
    return buffer.getvalue()
