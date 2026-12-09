"""Lineup selection validation shared by the dashboard and the predictor API."""

from __future__ import annotations

MAX_STARTERS = 11


def validate_lineup(
    starters: list[str] | None,
    bench: list[str] | None,
    ruled_out: list[str] | None,
) -> list[str]:
    """Return a list of conflict messages for a lineup selection.

    Conflicts:
    * a player cannot be a starter and also ruled out,
    * a player cannot be a starter and also bench,
    * a player cannot be bench and also ruled out,
    * more than ``MAX_STARTERS`` players cannot be starters.
    """
    starter_set = set(starters or [])
    bench_set = set(bench or [])
    out_set = set(ruled_out or [])

    messages = []
    for name in sorted(starter_set & out_set):
        messages.append(f"{name} is both a starter and ruled out")
    for name in sorted(starter_set & bench_set):
        messages.append(f"{name} is both a starter and bench")
    for name in sorted(bench_set & out_set):
        messages.append(f"{name} is both bench and ruled out")
    if len(starter_set) > MAX_STARTERS:
        messages.append(f"more than {MAX_STARTERS} starters selected")
    return messages
