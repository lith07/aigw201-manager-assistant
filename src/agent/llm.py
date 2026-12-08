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
STATUS_TIMEOUT_S = 5  # the quick check in the app's header must not hold the page up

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


def server_status(settings: Settings | None = None) -> tuple[bool, str]:
    """Does the server answer, and does it have the model? Only asks for the model list (no
    chat), with a short timeout: the app shows the result in its header on every page."""
    settings = settings or get_settings()
    headers = client_kwargs(settings)["headers"]
    client = Client(host=settings.ollama_base_url, headers=headers, timeout=STATUS_TIMEOUT_S)
    try:
        models = [m.model for m in client.list().models]
    except Exception as error:  # noqa: BLE001 - every failure gets a readable next step
        return False, explain_error(error, settings)
    if settings.ollama_model not in models:
        return False, f"{settings.ollama_model} is not on the server (found: {models})."
    return True, f"{settings.ollama_model} is on the server"


def run_checks(settings: Settings | None = None) -> list[tuple[bool, str]]:
    """Does the server answer, have the model, and call a tool? One (passed, message) per check.
    Used by the command line below and by the app's sidebar."""
    settings = settings or get_settings()
    ready, message = server_status(settings)
    if not ready:
        return [(False, message)]
    results = [(True, message)]

    client = make_client(settings)
    start = time.perf_counter()
    try:
        reply = client.chat(
            model=settings.ollama_model,
            messages=[{"role": "user", "content": "What were total sales last month?"}],
            tools=[TEST_TOOL],
        )
    except Exception as error:  # noqa: BLE001
        return [*results, (False, explain_error(error, settings))]
    seconds = time.perf_counter() - start

    calls = reply.message.tool_calls or []
    if not calls:
        message = f"the model answered without calling the tool: {reply.message.content!r}"
        return [*results, (False, message)]
    call = calls[0].function
    return [*results, (True, f"tool call {call.name}({dict(call.arguments)}) in {seconds:.1f}s")]


def check_connection(settings: Settings | None = None) -> bool:
    """Print the checks above. True if all pass."""
    settings = settings or get_settings()
    print(f"Server: {settings.ollama_base_url}")
    print(f"Token:  {'set' if settings.ollama_api_token else 'not set (fine for a local Ollama)'}")
    results = run_checks(settings)
    for passed, message in results:
        print(("OK    " if passed else "FAIL: ") + message)
    return all(passed for passed, _ in results)


def masked_url(url: str) -> str:
    """Show where the server is without giving away the full tunnel address (screenshots)."""
    scheme, _, rest = url.partition("://")
    host = rest.split("/")[0]
    if not host or host.startswith(("localhost", "127.0.0.1")):
        return url
    name, _, domain = host.partition(".")
    return f"{scheme}://{name[:4]}...{domain}"


if __name__ == "__main__":
    sys.exit(0 if check_connection() else 1)
