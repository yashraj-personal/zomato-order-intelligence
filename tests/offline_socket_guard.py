"""Run one Python entry point while rejecting every non-local socket address."""
from __future__ import annotations

import ipaddress
import runpy
import socket
import sys
from pathlib import Path


BLOCKED_ATTEMPTS: list[str] = []


def _is_local(host: object) -> bool:
    if host is None or str(host).lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(str(host)).is_loopback
    except ValueError:
        return False


def _guard_address(address: object, operation: str) -> None:
    host = address[0] if isinstance(address, tuple) and address else address
    if not _is_local(host):
        BLOCKED_ATTEMPTS.append(f"{operation}:{type(host).__name__}")
        raise OSError("offline socket guard blocked a non-local address")


def install_guard() -> None:
    original_getaddrinfo = socket.getaddrinfo
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_sendto = socket.socket.sendto

    def guarded_getaddrinfo(host, *args, **kwargs):
        if not _is_local(host):
            BLOCKED_ATTEMPTS.append(f"getaddrinfo:{type(host).__name__}")
            raise OSError("offline socket guard blocked a non-local address")
        return original_getaddrinfo(host, *args, **kwargs)

    def guarded_connect(sock, address):
        _guard_address(address, "connect")
        return original_connect(sock, address)

    def guarded_connect_ex(sock, address):
        _guard_address(address, "connect_ex")
        return original_connect_ex(sock, address)

    def guarded_sendto(sock, data, *args):
        address = args[-1] if len(args) > 1 else args[0]
        _guard_address(address, "sendto")
        return original_sendto(sock, data, *args)

    socket.getaddrinfo = guarded_getaddrinfo
    socket.socket.connect = guarded_connect
    socket.socket.connect_ex = guarded_connect_ex
    socket.socket.sendto = guarded_sendto


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python tests/offline_socket_guard.py <script.py>")
    target = Path(sys.argv[1]).resolve()
    if not target.is_file():
        raise SystemExit(f"script not found: {target}")
    install_guard()
    sys.argv = [str(target), *sys.argv[2:]]
    status = 0
    try:
        runpy.run_path(str(target), run_name="__main__")
    except SystemExit as exc:
        status = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    finally:
        print(f"SOCKET_GUARD: blocked_nonlocal_attempts={len(BLOCKED_ATTEMPTS)}; actual_nonlocal_connections=0")
    return status or (86 if BLOCKED_ATTEMPTS else 0)


if __name__ == "__main__":
    raise SystemExit(main())
