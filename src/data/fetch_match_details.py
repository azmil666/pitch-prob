"""Fetch and cache football-data.org match details for finished matches.

The competition-matches feed does not include lineups or goal events. The
single-match endpoint does, which gives us starts, minutes, goals and actual
scorers for player-level modelling and validation.

First full backfill is rate-limited to 10 requests/minute; subsequent runs only
fetch cache misses.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import FINISHED_MATCHES_PATH, MATCH_DETAILS_DIR, ensure_dirs
from src.data.api_client import (
    ApiError,
    RateLimiter,
    build_session,
    get_json,
    require_keys,
    write_json_atomic,
)

API_BASE = "https://api.football-data.org/v4/matches"
REQUIRED_KEYS = ("id", "utcDate", "status", "homeTeam", "awayTeam", "score")


def fetch_one_match_detail(session, api_key: str, match_id: int, limiter: RateLimiter) -> dict:
    limiter.wait()
    payload = get_json(
        session,
        f"{API_BASE}/{match_id}",
        headers={"X-Auth-Token": api_key},
    )
    require_keys(payload, REQUIRED_KEYS, f"match {match_id}")
    write_json_atomic(MATCH_DETAILS_DIR / f"{match_id}.json", payload)
    return payload


def fetch_pending_match_details(
    season: int | None = None,
    limit: int | None = None,
    force: bool = False,
) -> dict[str, int]:
    """Fetch details for finished football-data matches not already cached.

    Returns counts for `fetched`, `skipped`, and `failed`.
    """
    ensure_dirs()
    load_dotenv()
    api_key = os.getenv("FOOTBALL_DATA_ORG_KEY")
    if not api_key:
        raise RuntimeError("FOOTBALL_DATA_ORG_KEY not found in .env")

    finished = pd.read_csv(FINISHED_MATCHES_PATH)
    finished = finished[
        (finished["source"] == "football_data") & (finished["status"] == "FINISHED")
    ].copy()
    if season is not None:
        finished = finished[finished["season"] == season]

    finished["date"] = pd.to_datetime(finished["date"], utc=True, errors="coerce")
    finished = finished.sort_values("date")
    match_ids = [
        int(match_id) for match_id in finished["source_match_id"].dropna().unique()
    ]
    if limit is not None:
        match_ids = match_ids[-limit:]

    session = build_session()
    limiter = RateLimiter(6.0)
    counts = {"fetched": 0, "skipped": 0, "failed": 0}

    for match_id in match_ids:
        output_path = MATCH_DETAILS_DIR / f"{match_id}.json"
        if output_path.exists() and not force:
            counts["skipped"] += 1
            continue
        try:
            fetch_one_match_detail(session, api_key, match_id, limiter)
            counts["fetched"] += 1
        except ApiError as exc:
            counts["failed"] += 1
            print(f"[match {match_id}] {exc}")

    print(
        f"Match details: fetched={counts['fetched']} skipped={counts['skipped']} "
        f"failed={counts['failed']} -> {MATCH_DETAILS_DIR}"
    )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, default=None, help="Filter by season start year")
    parser.add_argument("--limit", type=int, default=None, help="Fetch at most N newest matches")
    parser.add_argument("--force", action="store_true", help="Refetch cached matches")
    args = parser.parse_args()
    fetch_pending_match_details(season=args.season, limit=args.limit, force=args.force)


if __name__ == "__main__":
    main()
