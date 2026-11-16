"""No public-network access, model/tokenizer downloads, telemetry or tracing."""
import os
import socket

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1"
os.environ["DO_NOT_TRACK"] = "1"

import pytest


@pytest.fixture(autouse=True)
def local_fixture_network_only(monkeypatch):
    connect = socket.socket.connect
    def guarded(sock, address):
        if isinstance(address, tuple) and address[0] in {"127.0.0.1", "::1"}:
            return connect(sock, address)
        raise AssertionError("External network forbidden in baseline tests")
    monkeypatch.setattr(socket.socket, "connect", guarded)
    monkeypatch.setattr(socket.socket, "connect_ex",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("No connect_ex")))
