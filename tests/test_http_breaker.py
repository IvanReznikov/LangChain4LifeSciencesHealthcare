"""Per-host fast-fail breaker for the shared HTTP helper (no real network calls)."""

import time

import pytest
import requests

import langgraph_app.tools._http as http

DOWN = "https://eutils.example.org/api"


@pytest.fixture(autouse=True)
def clean_breaker(monkeypatch):
    http.reset_breaker()
    monkeypatch.setattr(http, "BREAKER_SECONDS", 60)
    yield
    http.reset_breaker()


def _fail(*_args, **_kwargs):
    raise requests.ConnectionError("no route to host")


def test_connection_failure_trips_the_host_and_later_calls_return_at_once(monkeypatch):
    calls = []

    def counted(*args, **kwargs):
        calls.append(args[1])
        raise requests.ConnectTimeout("timed out")

    monkeypatch.setattr(http.requests, "request", counted)
    with pytest.raises(requests.Timeout):
        http.get_json(DOWN)
    assert http.is_open(DOWN)
    with pytest.raises(http.HostUnreachable):
        http.get_json(DOWN, params={"a": 1})
    with pytest.raises(http.HostUnreachable):
        http.post_form("https://eutils.example.org/other", {})
    with pytest.raises(http.HostUnreachable):
        http.get_text("https://EUTILS.example.org/x")
    assert calls == [DOWN]  # one real attempt, then fast fails (case-insensitive host)

    err = http.error_result("lit_search", http.HostUnreachable("x skipped"))
    assert "HostUnreachable" in err["summary"] and any("network connection" in w for w in err["warnings"])


def test_other_hosts_and_http_errors_are_not_affected(monkeypatch):
    calls = []

    def fail_counted(method, url, **kwargs):
        calls.append(url)
        raise requests.ConnectionError("no route to host")

    monkeypatch.setattr(http.requests, "request", fail_counted)
    with pytest.raises(requests.ConnectionError):
        http.get_json(DOWN)
    assert http.is_open(DOWN) and not http.is_open("https://pubchem.example.org/rest/p")
    with pytest.raises(requests.ConnectionError):  # another host is still attempted
        http.get_json("https://pubchem.example.org/rest/p")
    assert len(calls) == 2

    class Responded:
        status_code = 503

        def raise_for_status(self):
            raise requests.HTTPError("503 Server Error", response=self)

    monkeypatch.setattr(http.requests, "request", lambda *a, **k: Responded())
    for _ in range(2):
        with pytest.raises(requests.HTTPError) as info:
            http.get_json("https://slow.example.org/api")  # the host answered: nothing to trip
    assert not http.is_open("https://slow.example.org/api")
    assert "(HTTPError 503)" in http.error_result("pubchem_query", info.value)["summary"]


def test_breaker_reopens_after_the_window(monkeypatch):
    monkeypatch.setattr(http, "BREAKER_SECONDS", 0.05)
    monkeypatch.setattr(http.requests, "request", _fail)
    with pytest.raises(requests.ConnectionError):
        http.get_json(DOWN)

    class Ok:
        def raise_for_status(self):
            return None

        def json(self):
            return {"ok": True}

    monkeypatch.setattr(http.requests, "request", lambda *a, **k: Ok())
    with pytest.raises(http.HostUnreachable):
        http.get_json(DOWN)
    time.sleep(0.08)
    assert http.get_json(DOWN) == {"ok": True} and not http.is_open(DOWN)
