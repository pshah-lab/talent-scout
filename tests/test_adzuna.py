import httpx

from scout import adzuna
from scout.tools import search_jobs


class Resp:
    def __init__(self, status, payload=None, headers=None):
        self.status_code, self._payload, self.headers, self.text = status, payload or {}, headers or {}, "x"

    def json(self):
        return self._payload


def test_retries_on_rate_limit_then_succeeds(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "a")
    monkeypatch.setenv("ADZUNA_APP_KEY", "b")
    monkeypatch.setattr(adzuna.time, "sleep", lambda s: None)
    replies = [Resp(429, headers={"Retry-After": "1"}), httpx.TimeoutException("slow"), Resp(200, {"count": 1, "results": [{"id": 1}]})]

    def fake_get(url, params, timeout):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(adzuna.httpx, "get", fake_get)
    data = adzuna.search_page(what="data analyst", where="", country="in")
    assert data["count"] == 1 and not replies


def test_tool_reports_errors_instead_of_raising(monkeypatch):
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.setenv("ADZUNA_APP_ID", "")
    msg = search_jobs.invoke({"type": "tool_call", "id": "1", "name": "search_jobs",
                              "args": {"title": "data analyst", "country": "in"}})
    assert msg.content.startswith("ERROR") and msg.artifact["postings"] == []
    msg = search_jobs.invoke({"type": "tool_call", "id": "2", "name": "search_jobs",
                              "args": {"title": "data analyst", "country": "xx"}})
    assert "not supported" in msg.content
