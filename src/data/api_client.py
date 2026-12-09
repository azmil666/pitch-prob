"""Small HTTP helpers shared by the data-ingestion scripts.

Provides retry/backoff, a reusable rate limiter, lightweight response
validation, and atomic JSON writes so an interrupted refresh cannot leave a
truncated cache file behind.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class ApiError(RuntimeError):
    """Raised when an API response is unusable."""


def build_session(total_retries: int = 4, backoff_factor: float = 1.5) -> requests.Session:
    """Return a session that retries transient failures with exponential backoff."""
    session = requests.Session()
    retry = Retry(
        total=total_retries,
        connect=total_retries,
        read=total_retries,
        status=total_retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


class RateLimiter:
    """Enforce a minimum interval between requests to respect free-tier quotas."""

    def __init__(self, min_interval_seconds: float = 6.0):
        self.min_interval_seconds = min_interval_seconds
        self._last_request = 0.0

    def wait(self) -> None:
        elapsed = time.monotonic() - self._last_request
        remaining = self.min_interval_seconds - elapsed
        if remaining > 0:
            time.sleep(remaining)
        self._last_request = time.monotonic()


def get_json(
    session: requests.Session,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """GET a URL and return a validated JSON object."""
    response = session.get(url, headers=headers, params=params, timeout=timeout)
    if response.status_code >= 400:
        raise ApiError(
            f"GET {url} failed with HTTP {response.status_code}: {response.text[:300]}"
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise ApiError(f"GET {url} returned a non-JSON response") from exc
    if not isinstance(payload, dict):
        raise ApiError(f"GET {url} returned {type(payload).__name__}, expected an object")
    return payload


def require_keys(payload: dict[str, Any], keys: tuple[str, ...], context: str) -> None:
    """Validate that required top-level keys are present."""
    missing = [key for key in keys if key not in payload]
    if missing:
        raise ApiError(f"{context} response missing keys: {', '.join(missing)}")


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON via a temporary file and atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
