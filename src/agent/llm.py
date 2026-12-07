"""Connection to the Ollama server: on a Kaggle GPU behind ngrok (Step 6), or a local Ollama.

Check the connection from the laptop with:

    python -m src.agent.llm
"""

from __future__ import annotations

import sys
import time

import httpx
from ollama import Client, ResponseError

from src.config import Settings, get_settings

REQUEST_TIMEOUT_S = 180  # the first request after a restart also loads the model into GPU memory

# A tiny tool, only to check that the model answers with a tool call (function calling).
TEST_TOOL = {
    "type": "function",
    "function": {
        "name": "sales_summary",
        "description": "Total revenue for a period.",
        "parameters": {
            "type": "object",
            "properties": {"period": {"type": "string", "description": "e.g. last_month"}},
            "required": ["period"],
        },
    },
}


def client_kwargs(settings: Settings | None = None) -> dict:
    """HTTP options for every request to Ollama (also passed to LangChain's ChatOllama).

    The ngrok tunnel rejects any request without the Bearer token, before it reaches Kaggle.
    """
    settings = settings or get_settings()
    headers = {}
    if settings.ollama_api_token:
        headers["Authorization"] = f"Bearer {settings.ollama_api_token}"
    return {"headers": headers, "timeout": REQUEST_TIMEOUT_S}


def make_client(settings: Settings | None = None) -> Client:
    settings = settings or get_settings()
    return Client(host=settings.ollama_base_url, **client_kwargs(settings))


def explain_error(error: Exception, settings: Settings) -> str:
    """Turn a connection error into a next step a person can follow."""
    if isinstance(error, ResponseError) and error.status_code == 401:
        return (
            "The tunnel refused the token: OLLAMA_API_TOKEN in .env must be exactly the same "
            "as the Kaggle secret OLLAMA_API_TOKEN."
        )
    if isinstance(error, ResponseError) and error.status_code in (404, 502, 503, 504):
        return (
            f"{settings.ollama_base_url} answered {error.status_code}: the Kaggle notebook is "
            "probably not running. Start notebooks/03_ollama_server.ipynb and wait for the "
            "'Public URL' line."
        )
    # the ollama client turns a refused connection into the built-in ConnectionError
    if isinstance(error, ConnectionError | httpx.ConnectError | httpx.TimeoutException):
        return (
            f"Cannot reach {settings.ollama_base_url}. Check OLLAMA_BASE_URL in .env (the URL the "
            "Kaggle notebook printed) and that the notebook is still running."
        )
    return f"{type(error).__name__}: {error}"


def check_connection(settings: Settings | None = None) -> bool:
    """Print whether the server answers, has the model, and can call a tool. True if all pass."""
    settings = settings or get_settings()
    client = make_client(settings)
    print(f"Server: {settings.ollama_base_url}")
    print(f"Token:  {'set' if settings.ollama_api_token else 'not set (fine for a local Ollama)'}")
    try:
        models = [m.model for m in client.list().models]
        if settings.ollama_model not in models:
            print(f"FAIL: {settings.ollama_model} is not on the server (found: {models}).")
            return False
        print(f"OK    {settings.ollama_model} is on the server")

        start = time.perf_counter()
        reply = client.chat(
            model=settings.ollama_model,
            messages=[{"role": "user", "content": "What were total sales last month?"}],
            tools=[TEST_TOOL],
        )
        seconds = time.perf_counter() - start
    except Exception as error:  # noqa: BLE001 - every failure gets a readable next step
        print("FAIL: " + explain_error(error, settings))
        return False

    calls = reply.message.tool_calls or []
    if not calls:
        print(f"FAIL: the model answered without calling the tool: {reply.message.content!r}")
        return False
    call = calls[0].function
    print(f"OK    tool call {call.name}({dict(call.arguments)}) in {seconds:.1f}s")
    return True


if __name__ == "__main__":
    sys.exit(0 if check_connection() else 1)
