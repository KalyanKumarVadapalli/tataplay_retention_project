"""llm_client.py -- Reliable chat-completion client wrapping mock_llm.py with an optional live endpoint switch."""

import os
import time
from typing import Any, Dict, List, Optional
import requests
import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3
DEFAULT_MODEL = "openai/gpt-4o-mini"
LIVE_URL = os.getenv("LLM_API_URL", "https://openrouter.ai/api/v1/chat/completions")

_CLIENT_STATS = {"rate_limit_retries": 0, "length_truncations": 0}


def reset_client_stats() -> None:
    """Reset internal tracking counters for rate-limit retries and length truncations."""
    _CLIENT_STATS["rate_limit_retries"] = 0
    _CLIENT_STATS["length_truncations"] = 0


def get_client_stats() -> Dict[str, int]:
    """Return a copy of the client's retry and truncation counters."""
    return dict(_CLIENT_STATS)


class LLMClientError(RuntimeError):
    """Raised when the chat-completion endpoint returns a non-retryable HTTP error."""


def _dispatch_post(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout: float = 30.0,
) -> Any:
    """Send the POST request either to mock_llm (default) or to a live endpoint when LLM_MODE=live."""
    mode = os.getenv("LLM_MODE", "mock").strip().lower()
    if mode == "live":
        return requests.post(url, headers=headers, json=payload, timeout=timeout)
    return mock_llm.post(url, headers=headers, json=payload, timeout=timeout)


def call_llm(
    messages: List[Dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 300,
    model: str = DEFAULT_MODEL,
    url: Optional[str] = None,
    api_key: Optional[str] = None,
    return_meta: bool = False,
) -> Any:
    """Call the chat-completion endpoint with exponential backoff on HTTP 429 only.

    Args:
        messages: List of role/content dictionaries (system, user, assistant).
        temperature: Sampling temperature passed in the JSON payload.
        max_tokens: Maximum completion tokens passed in the JSON payload.
        model: Model identifier string (defaults to 'openai/gpt-4o-mini').
        url: Optional URL override (defaults to mock_llm.URL in mock mode or LIVE_URL in live mode).
        api_key: Optional bearer token override; in live mode reads OPENROUTER_API_KEY from env.
        return_meta: When True, returns (content, finish_reason) instead of content alone.

    Returns:
        Generated text string, or (text, finish_reason) tuple if return_meta is True.

    Raises:
        LLMClientError: On HTTP 400, 401, 404, unexpected status codes, or exhausted 429 retries.
    """
    mode = os.getenv("LLM_MODE", "mock").strip().lower()
    target_url = url or (LIVE_URL if mode == "live" else mock_llm.URL)

    if api_key is not None:
        token = api_key
    elif mode == "live":
        token = os.getenv("OPENROUTER_API_KEY", "")
    else:
        token = "offline-mock-token"

    headers: Dict[str, str] = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    last_error_text = ""
    for attempt in range(MAX_RETRIES + 1):
        resp = _dispatch_post(target_url, headers=headers, payload=payload)
        status = resp.status_code

        if status == 200:
            body = resp.json()
            choice = body["choices"][0]
            content = choice["message"]["content"]
            finish_reason = choice.get("finish_reason", "stop")
            if finish_reason == "length":
                _CLIENT_STATS["length_truncations"] += 1
                print(f"[llm_client] Warning: response truncated (finish_reason='length', max_tokens={max_tokens}).")
            return (content, finish_reason) if return_meta else content

        if status == 429:
            last_error_text = getattr(resp, "text", "Rate limit exceeded")
            if attempt < MAX_RETRIES:
                _CLIENT_STATS["rate_limit_retries"] += 1
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue
            raise LLMClientError(f"HTTP 429 Rate Limit exceeded after {MAX_RETRIES} retries: {last_error_text}")

        if status in (400, 401, 404):
            err_detail = getattr(resp, "text", "")
            raise LLMClientError(f"HTTP {status} non-retryable client error: {err_detail}")

        raise LLMClientError(f"Unexpected HTTP {status}: {getattr(resp, 'text', '')}")

    raise LLMClientError(f"Request failed after retries: {last_error_text}")


def run_client_demos() -> None:
    """Run the four Part D Task 1 client verification demonstrations."""
    print("--- Task 1: LLM Client Demonstrations ---")

    # (a) Missing Authorization -> 401; wrong URL -> 404
    mock_llm.reset()
    try:
        call_llm([{"role": "user", "content": "Hello"}], api_key="")
    except LLMClientError as exc:
        print(f"(a1) No Authorization header -> {exc}")

    try:
        call_llm(
            [{"role": "user", "content": "Hello"}],
            url="https://openrouter.ai/api/v1/wrong_endpoint",
        )
    except LLMClientError as exc:
        print(f"(a2) Wrong URL -> {exc}")

    # (b) max_tokens=3 -> finish_reason == 'length'
    mock_llm.reset()
    text_trunc, finish_reason = call_llm(
        [{"role": "user", "content": "Explain Tata Play plans in detail."}],
        max_tokens=3,
        return_meta=True,
    )
    print(f"(b) max_tokens=3 -> finish_reason='{finish_reason}', text='{text_trunc}'")
    assert finish_reason == "length"

    # (c) Stateless memory check
    mock_llm.reset()
    ans_no_mem = call_llm([{"role": "user", "content": "What is my name?"}])
    ans_with_mem = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"},
    ])
    print(f"(c) Without prior turn: '{ans_no_mem}' | With prior turn: '{ans_with_mem}'")
    assert ans_no_mem == "I do not know your name."
    assert ans_with_mem == "Your name is Asha."

    # (d) 30 simple calls -> 3 rate limits recovered, 33 total post() calls
    mock_llm.reset()
    reset_client_stats()
    for i in range(30):
        _ = call_llm([{"role": "user", "content": f"Ping {i}"}])
    stats = get_client_stats()
    total_posts = mock_llm._state["calls"]
    print(
        f"(d) 30 loop calls -> recovered 429s: {stats['rate_limit_retries']}, "
        f"total mock_llm.post calls: {total_posts}"
    )
    assert stats["rate_limit_retries"] == 3
    assert total_posts == 33


if __name__ == "__main__":
    run_client_demos()