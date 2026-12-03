"""
LangGraph LifeScienceBench — Shared HTTP helpers for public life-science APIs.
Thin wrapper around requests with timeouts, a per-host fast-fail breaker and
graceful error reporting.
"""

import re
import threading
import time
from typing import Any
from urllib.parse import quote, urlparse

import requests

DEFAULT_TIMEOUT = 20  # seconds
_UA = "LifeScienceBench/1.0 (research; https://github.com/IvanReznikov/LangChain4LifeSciencesHealthcare)"


def quote_path(value: str, safe: str = "") -> str:
    """Encode free text that goes into a URL *path* segment (names, identifiers).

    requests only escapes query strings: a raw ``/``, ``?`` or ``#`` inside a path segment
    would silently change which resource is requested.
    """
    return quote(str(value).strip(), safe=safe)


def clean_query_value(value: str) -> str:
    """Make free text safe inside hand-built query languages (openFDA ``field:"..."``,
    WHO OData ``contains(x,'...')``): drop quotes, backslashes and control characters."""
    return re.sub(r"[\"'\\`%\x00-\x1f\x7f]", "", str(value)).strip()

# A host that just failed to connect is skipped for a while: a run may call up to three
# public APIs per team, and an offline machine should not wait out the full timeout on each.
BREAKER_SECONDS = 60
_breaker: dict[str, float] = {}
_breaker_lock = threading.Lock()


class HostUnreachable(ConnectionError):
    """Raised at once when a recent attempt to reach the host failed."""


def is_open(url_or_host: str) -> bool:
    """True while the breaker for this host is tripped."""
    host = urlparse(url_or_host).netloc.lower() or url_or_host.lower()
    with _breaker_lock:
        return _breaker.get(host, 0.0) > time.monotonic()


def reset_breaker() -> None:
    with _breaker_lock:
        _breaker.clear()


def _check(host: str) -> None:
    with _breaker_lock:
        until = _breaker.get(host, 0.0)
    if until > time.monotonic():
        raise HostUnreachable(
            f"{host} skipped: an attempt to reach it failed within the last {BREAKER_SECONDS}s"
        )


def _trip(host: str) -> None:
    with _breaker_lock:
        _breaker[host] = time.monotonic() + BREAKER_SECONDS


def _request(
    method: str, url: str, *, params: dict | None = None, data: dict | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> requests.Response:
    host = urlparse(url).netloc.lower()
    _check(host)
    try:
        resp = requests.request(
            method, url, params=params, data=data, timeout=timeout, headers={"User-Agent": _UA}
        )
    except (requests.ConnectionError, requests.Timeout):
        _trip(host)
        raise
    resp.raise_for_status()  # an HTTP error status means the host answered: nothing to trip
    return resp


def get_json(url: str, params: dict | None = None, timeout: int = DEFAULT_TIMEOUT) -> dict[str, Any]:
    """GET a JSON API endpoint. Raises requests exceptions on failure."""
    return _request("GET", url, params=params, timeout=timeout).json()


def get_text(url: str, params: dict | None = None, timeout: int = DEFAULT_TIMEOUT) -> str:
    """GET a text endpoint. Raises requests exceptions on failure."""
    return _request("GET", url, params=params, timeout=timeout).text


def post_form(url: str, data: dict, timeout: int = DEFAULT_TIMEOUT) -> str:
    """POST form-encoded data, return text response."""
    return _request("POST", url, data=data, timeout=timeout).text


def error_result(tool: str, exc: Exception) -> dict[str, Any]:
    """Standardize network/API failures into the bench result schema."""
    detail = getattr(exc, "response", None)
    code = detail.status_code if detail is not None else ""
    warnings = ["Upstream API may be down, rate-limited, or input not found."]
    if isinstance(exc, HostUnreachable):
        warnings.append(
            "Check the network connection; calls to this host resume automatically after a minute."
        )
    return {
        "tool": tool,
        "status": "error",
        "summary": f"API request failed ({type(exc).__name__}{' ' + str(code) if code else ''}): {exc}",
        "data": {},
        "warnings": warnings,
    }
