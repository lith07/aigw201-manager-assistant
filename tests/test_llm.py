"""Tests for src/agent/llm.py (no server needed)."""

from dataclasses import replace

import httpx
from ollama import ResponseError

from src.agent.llm import client_kwargs, explain_error, make_client, masked_url, run_checks
from src.config import get_settings


def settings(**changes):
    return replace(get_settings(), **changes)


def test_token_is_sent_as_a_bearer_header():
    kwargs = client_kwargs(settings(ollama_api_token="abc123"))
    assert kwargs["headers"] == {"Authorization": "Bearer abc123"}


def test_no_header_without_a_token():
    assert client_kwargs(settings(ollama_api_token=""))["headers"] == {}


def test_client_uses_the_url_and_header():
    client = make_client(
        settings(ollama_base_url="https://example.ngrok-free.dev", ollama_api_token="t0k")
    )
    assert str(client._client.base_url).startswith("https://example.ngrok-free.dev")
    assert client._client.headers["Authorization"] == "Bearer t0k"


def test_errors_say_what_to_do():
    s = settings(ollama_base_url="https://example.ngrok-free.dev")
    assert "OLLAMA_API_TOKEN" in explain_error(ResponseError("unauthorized", 401), s)
    assert "not running" in explain_error(ResponseError("offline", 404), s)
    assert "OLLAMA_BASE_URL" in explain_error(httpx.ConnectError("no route"), s)
    assert "OLLAMA_BASE_URL" in explain_error(ConnectionError("Failed to connect"), s)


def test_tunnel_address_is_masked_for_screenshots():
    assert masked_url("https://quiet-river-1234.ngrok-free.dev") == "https://quie...ngrok-free.dev"
    assert masked_url("http://localhost:11434") == "http://localhost:11434"


def test_checks_report_an_unreachable_server():
    [(passed, message)] = run_checks(settings(ollama_base_url="http://127.0.0.1:9"))
    assert not passed and "OLLAMA_BASE_URL" in message
