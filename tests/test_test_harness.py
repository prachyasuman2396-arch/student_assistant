"""Guards for the test harness itself: unit tests must stay offline and bounded."""
import os
import socket

import pytest
from pytest_socket import SocketBlockedError


def test_unit_tests_cannot_open_network_sockets():
    with pytest.raises(SocketBlockedError):
        socket.create_connection(("api.groq.com", 443), timeout=1)


def test_huggingface_hub_is_offline():
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_timeout_is_enforced(request):
    assert request.config.getoption("timeout") == 60
