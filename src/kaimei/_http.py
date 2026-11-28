"""Low-level HTTP transport."""

from __future__ import annotations

import json
import random
import time
from typing import Any, Dict, Mapping, Optional, Set, Union
from urllib.parse import urlencode

import httpx

from .errors import APIConnectionError, error_from_response

DEFAULT_BASE_URL = "https://api.kaimei.ai"
DEFAULT_TIMEOUT = 120.0
#: Seconds to open a connection. A host that does not answer fails in this long, not after the whole timeout: one
#: timeout covering both made each call against an unreachable host block for about 8 minutes across its retries.
DEFAULT_CONNECT_TIMEOUT = 10.0
#: The longest the API may ask a call to wait (Retry-After) for the call still to wait and retry. An hourly rate
#: limit can ask for most of an hour; past this the call raises RateLimitError at once, carrying ``retry_after``,
#: instead of holding the caller's thread (it used to sleep 30 s three times, then raise anyway).
MAX_RETRY_AFTER = 30.0
#: The most one call spends waiting between its attempts in all, whatever ``max_retries`` allows.
MAX_RETRY_WAIT = 60.0
RETRYABLE_STATUS: Set[int] = {429, 502, 503, 504}
IDEMPOTENT_METHODS = {"GET", "HEAD", "OPTIONS"}
#: Failures that happen before a request reaches the server, so any method can be retried.
NOT_SENT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)


class Transport:
    def __init__(
        self,
        *,
        api_key: Optional[str],
        base_url: str,
        timeout: Union[float, httpx.Timeout],
        user_agent: str,
        extra_headers: Optional[Mapping[str, str]] = None,
        max_retries: int = 3,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        max_retry_wait: float = MAX_RETRY_WAIT,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.max_retries = max(0, int(max_retries))
        self.max_retry_wait = max(0.0, float(max_retry_wait))
        if not isinstance(timeout, httpx.Timeout):
            # The read stays as long as asked (an analysis, a large upload); opening the connection does not.
            timeout = httpx.Timeout(float(timeout), connect=min(float(connect_timeout), float(timeout)))
        headers = {
            "Accept": "application/json",
            "User-Agent": user_agent,
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if extra_headers:
            headers.update(extra_headers)
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, headers=headers)

    def close(self) -> None:
        self._client.close()

    def request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        json_body: Any = None,
        content: Optional[bytes] = None,
        raw: bool = False,
        expected: Optional[int] = None,
    ) -> Any:
        """Send one request. ``content`` uploads raw bytes; ``raw`` returns the response bytes."""
        query = _clean_params(params)
        url = path if path.startswith("http") else path
        verb = method.upper()
        headers: Optional[Dict[str, str]] = None
        if json_body is not None:
            headers = {"Content-Type": "application/json"}
            content = encode_json(json_body)
        elif content is not None:
            headers = {"Content-Type": "application/octet-stream"}
        if raw:
            headers = {**(headers or {}), "Accept": "application/octet-stream"}
        last_error: Optional[Exception] = None
        waited = 0.0
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.request(
                    verb,
                    url,
                    params=query or None,
                    content=content,
                    headers=headers,
                )
            except httpx.HTTPError as exc:
                last_error = exc
                # A POST that timed out may still be running on the server; sending it again would
                # apply it twice (a batch of predictions logged four times). Retry only requests that
                # are safe to repeat, or that never reached the server.
                if not (verb in IDEMPOTENT_METHODS or isinstance(exc, NOT_SENT_ERRORS)):
                    raise APIConnectionError(
                        f"No response from Kaimei at {self.base_url}: {exc}. The {verb} was not retried "
                        "because the server may already have applied it."
                    ) from exc
                delay = _backoff(attempt)
                if attempt >= self.max_retries or waited + delay > self.max_retry_wait:
                    raise APIConnectionError(f"Could not reach Kaimei at {self.base_url}: {exc}") from exc
                time.sleep(delay)
                waited += delay
                continue

            if raw and 200 <= response.status_code < 300:
                return response.content
            if expected is not None and response.status_code == expected:
                return _empty_or_decode(response)
            if 200 <= response.status_code < 300:
                return _empty_or_decode(response)
            if _should_retry(verb, response.status_code) and attempt < self.max_retries:
                pause = _retry_delay(response, attempt)
                if pause is not None and waited + pause <= self.max_retry_wait:
                    time.sleep(pause)
                    waited += pause
                    continue
            raise error_from_response(response.status_code, _decode(response), response.headers)

        raise APIConnectionError(f"Could not reach Kaimei at {self.base_url}: {last_error}")


def encode_json(body: Any) -> bytes:
    """Compact JSON, as httpx sends it, that also accepts NumPy arrays and scalars."""
    try:
        return _dumps(body)
    except ValueError:
        pass
    # pandas and numpy write a missing value as NaN. JSON has no NaN, and its word for that is null.
    try:
        return _dumps(_null_for_nan(json.loads(json.dumps(body, default=_json_default))))
    except ValueError as exc:
        raise ValueError(_why_not_sent(exc)) from exc


def _why_not_sent(exc: ValueError) -> str:
    """Why a body cannot be written as JSON, said as what is wrong with it: a number that is not finite, text
    that is not text, or a list or a dict that holds itself."""
    if isinstance(exc, UnicodeEncodeError):
        # The JSON text, and where in it the character is: what comes just before usually names the value.
        text = str(exc.object)
        code = f"U+{ord(text[exc.start]):04X}" if 0 <= exc.start < len(text) else "a surrogate"
        before = text[max(0, exc.start - 40) : exc.start]
        return (
            f"This can't be sent to Kaimei: its text holds a character that cannot be written as UTF-8 ({code}, half of "
            f"a pair whose other half is missing{f', right after {before!r}' if before else ''}). Take it out or "
            "replace it."
        )
    said = str(exc)
    if said.startswith("Out of range float values"):
        return "Infinity can't be sent to Kaimei, because JSON can't hold it. Replace it with a number."
    if said.startswith("Circular reference"):
        return (
            "This can't be sent to Kaimei: it holds itself (a list or a dict that is inside itself), and JSON can't "
            "write that."
        )
    return f"This can't be sent to Kaimei, because it can't be written as JSON: {said}"


def _null_for_nan(value: Any) -> Any:
    if isinstance(value, float) and value != value:
        return None
    if isinstance(value, dict):
        return {key: _null_for_nan(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_null_for_nan(item) for item in value]
    return value


def _dumps(body: Any) -> bytes:
    return json.dumps(body, default=_json_default, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )


def _json_default(value: Any) -> Any:
    # NumPy arrays and scalars (and anything else array-like) serialize as their Python values.
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _empty_or_decode(response: httpx.Response) -> Any:
    if response.status_code == 204 or not response.content:
        return None
    return _decode(response)


def _should_retry(method: str, status_code: int) -> bool:
    if status_code == 429:
        return True
    return method in IDEMPOTENT_METHODS and status_code in RETRYABLE_STATUS


def _retry_delay(response: httpx.Response, attempt: int) -> Optional[float]:
    """How long to wait before trying again, or ``None`` when the API asks for longer than is worth blocking for."""
    header = response.headers.get("Retry-After")
    if header:
        try:
            asked = max(float(header), 0.0)
        except ValueError:
            return _backoff(attempt)
        if asked > MAX_RETRY_AFTER:
            return None
        # A little later than asked, and not in step with every other client the same limit stopped.
        return asked + random.uniform(0.0, min(1.0, 0.1 * asked + 0.1))
    return _backoff(attempt)


def _backoff(attempt: int) -> float:
    """Full jitter: anywhere up to the doubling cap, so clients an outage stopped together do not retry together."""
    return random.uniform(0.0, min(0.5 * (2**attempt), 8.0))


def _decode(response: httpx.Response) -> Any:
    if not response.content:
        return None
    try:
        return response.json()
    except json.JSONDecodeError:
        return {"message": response.text}


def _clean_params(params: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not params:
        return {}
    cleaned: Dict[str, Any] = {}
    for key, value in params.items():
        if value is None:
            continue
        if isinstance(value, bool):
            cleaned[key] = "true" if value else "false"
        else:
            cleaned[key] = value
    return cleaned


def qs(params: Mapping[str, Any]) -> str:
    cleaned = _clean_params(params)
    return urlencode(cleaned, doseq=True)
