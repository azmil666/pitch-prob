import json

import pytest

from src.data.api_client import (
    ApiError,
    get_json,
    require_keys,
    write_json_atomic,
)


class _FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class _FakeSession:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def get(self, url, headers=None, params=None, timeout=None):
        self.calls.append((url, headers, params, timeout))
        return self.response


def test_get_json_returns_object():
    session = _FakeSession(_FakeResponse(payload={"ok": True}))
    assert get_json(session, "https://example.test") == {"ok": True}


def test_get_json_raises_on_http_error():
    session = _FakeSession(_FakeResponse(status_code=429, payload={}, text="slow down"))
    with pytest.raises(ApiError, match="HTTP 429"):
        get_json(session, "https://example.test")


def test_get_json_raises_on_non_object():
    session = _FakeSession(_FakeResponse(payload=[1, 2, 3]))
    with pytest.raises(ApiError, match="expected an object"):
        get_json(session, "https://example.test")


def test_require_keys_lists_missing_fields():
    with pytest.raises(ApiError, match="homeTeam, goals"):
        require_keys({"id": 1}, ("id", "homeTeam", "goals"), "match detail")


def test_write_json_atomic_leaves_no_temp_file(tmp_path):
    target = tmp_path / "nested" / "payload.json"
    write_json_atomic(target, {"a": 1})

    assert json.loads(target.read_text()) == {"a": 1}
    assert not (target.parent / "payload.json.tmp").exists()
