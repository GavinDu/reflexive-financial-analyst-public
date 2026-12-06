"""Fail-closed Python-level network guard for synthetic E2E execution."""

from __future__ import annotations


def _deny_network(*args, **kwargs):
    raise RuntimeError("RFA offline E2E blocked network access")


def install_offline_network_guard() -> None:
    """Block common Python networking APIs in this process and its children."""
    import http.client
    import socket
    import urllib.request

    socket.socket.connect = _deny_network
    socket.socket.connect_ex = _deny_network
    socket.socket.sendto = _deny_network
    socket.create_connection = _deny_network
    socket.getaddrinfo = _deny_network
    socket.gethostbyname = _deny_network
    socket.gethostbyname_ex = _deny_network
    http.client.HTTPConnection.connect = _deny_network
    urllib.request.urlopen = _deny_network
