# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reject private image targets and pin remote connections to validated IPs."""

import importlib.util
import socket
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

SCRIPT = Path(__file__).resolve().parents[4] / "fsdp_turbo/models/deepseek/deepseek_v41/image_processor.py"
SPEC = importlib.util.spec_from_file_location("image_processor_remote_test", SCRIPT)
processor = importlib.util.module_from_spec(SPEC)
with patch.dict(sys.modules, {"torch": SimpleNamespace(Tensor=object), "numpy": SimpleNamespace()}):
    sys.modules[SPEC.name] = processor
    SPEC.loader.exec_module(processor)


def _address_info(address):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 80))]


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.0.0.1",
        "169.254.169.254",
        "100.64.0.1",
        "224.0.0.1",
        "239.255.255.250",
        "240.0.0.1",
        "ff02::1",
        "2001:db8::1",
    ],
)
def test_rejects_non_public_address(monkeypatch, address):
    monkeypatch.setattr(processor.socket, "getaddrinfo", lambda *args, **kwargs: _address_info(address))
    with pytest.raises(ValueError, match="non-public"):
        processor._validate_remote_image_url("http://images.example/photo.png")


def test_rejects_mixed_dns_records(monkeypatch):
    monkeypatch.setattr(
        processor.socket,
        "getaddrinfo",
        lambda *args, **kwargs: _address_info("8.8.8.8") + _address_info("127.0.0.1"),
    )
    with pytest.raises(ValueError, match="non-public"):
        processor._validate_remote_image_url("http://images.example/photo.png")


@pytest.mark.parametrize("redirect", ["https://cdn.example/photo.png", "http://127.0.0.1/private"])
def test_redirect_is_revalidated(monkeypatch, redirect):
    calls = []

    class Connection:
        def __init__(self, host, port, addresses):
            calls.append((host, port, addresses))

        def request(self, *args, **kwargs):
            pass

        def getresponse(self):
            if len(calls) == 1:
                return SimpleNamespace(status=302, getheader=lambda name: redirect)
            return SimpleNamespace(status=200, read=lambda _limit: b"image bytes")

        def close(self):
            pass

    monkeypatch.setattr(
        processor.socket,
        "getaddrinfo",
        lambda *args, **kwargs: _address_info("8.8.8.8"),
    )
    monkeypatch.setattr(processor, "_PinnedHTTPConnection", Connection)
    monkeypatch.setattr(processor, "_PinnedHTTPSConnection", Connection)
    if "127.0.0.1" in redirect:
        with pytest.raises(ValueError, match="non-public"):
            processor._load_remote_image("http://images.example/photo.png")
        assert len(calls) == 1
    else:
        assert processor._load_remote_image("http://images.example/photo.png") == b"image bytes"
        assert calls == [
            ("images.example", 80, ("8.8.8.8",)),
            ("cdn.example", 443, ("8.8.8.8",)),
        ]


@pytest.mark.parametrize("image_size", [1024, 1025])
def test_remote_image_size_limit(monkeypatch, image_size):
    monkeypatch.setattr(processor, "_MAX_REMOTE_IMAGE_BYTES", 1024)
    monkeypatch.setattr(processor.socket, "getaddrinfo", lambda *args, **kwargs: _address_info("8.8.8.8"))
    read_sizes = []
    closed = []

    class Connection:
        def __init__(self, host, port, addresses):
            pass

        def request(self, *args, **kwargs):
            pass

        def getresponse(self):
            def read(limit):
                read_sizes.append(limit)
                return b"x" * min(image_size, limit)

            return SimpleNamespace(status=200, read=read)

        def close(self):
            closed.append(True)

    monkeypatch.setattr(processor, "_PinnedHTTPConnection", Connection)
    if image_size > 1024:
        with pytest.raises(ValueError, match="size limit"):
            processor._load_remote_image("http://images.example/photo.png")
    else:
        assert processor._load_remote_image("http://images.example/photo.png") == b"x" * image_size
    assert read_sizes == [1025]
    assert closed == [True]


@pytest.mark.parametrize("https", [False, True])
def test_connection_pins_ip_and_preserves_tls_host(monkeypatch, https):
    calls = []
    sock = object()
    monkeypatch.setattr(
        processor.socket,
        "create_connection",
        lambda address, timeout: calls.append(address) or sock,
    )
    cls = processor._PinnedHTTPSConnection if https else processor._PinnedHTTPConnection
    connection = cls("images.example", 443 if https else 80, ("8.8.8.8",))
    if https:
        monkeypatch.setattr(
            connection._context,
            "wrap_socket",
            lambda s, server_hostname: calls.append(server_hostname) or s,
        )
    connection.connect()
    assert calls == ([("8.8.8.8", 443), "images.example"] if https else [("8.8.8.8", 80)])


def test_failed_public_address_falls_back_without_new_dns_lookup(monkeypatch):
    attempts = []
    dns_calls = []
    sock = SimpleNamespace(close=lambda: None)

    def getaddrinfo(*args, **kwargs):
        dns_calls.append(args)
        return _address_info("8.8.8.8") + _address_info("1.1.1.1")

    def create_connection(address, timeout):
        attempts.append(address)
        if address[0] == "8.8.8.8":
            raise OSError("first address unavailable")
        return sock

    monkeypatch.setattr(processor.socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(processor.socket, "create_connection", create_connection)
    monkeypatch.setattr(processor._PinnedHTTPConnection, "request", lambda self, *args, **kwargs: self.connect())
    monkeypatch.setattr(
        processor._PinnedHTTPConnection,
        "getresponse",
        lambda self: SimpleNamespace(status=200, read=lambda _limit: b"image bytes"),
    )

    assert processor._load_remote_image("http://images.example/photo.png") == b"image bytes"
    assert attempts == [("8.8.8.8", 80), ("1.1.1.1", 80)]
    assert dns_calls == [("images.example", 80)]
