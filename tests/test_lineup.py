from src.predictions.lineup import MAX_STARTERS, validate_lineup


def test_no_conflicts_for_valid_lineup():
    assert validate_lineup(["A", "B"], ["C"], ["D"]) == []


def test_detects_starter_out_conflict():
    messages = validate_lineup(["A", "B"], ["C"], ["A"])
    assert any("A is both a starter and ruled out" in message for message in messages)


def test_detects_starter_bench_conflict():
    messages = validate_lineup(["A"], ["A"], [])
    assert any("A is both a starter and bench" in message for message in messages)


def test_detects_bench_out_conflict():
    messages = validate_lineup([], ["C"], ["C"])
    assert any("C is both bench and ruled out" in message for message in messages)


def test_detects_too_many_starters():
    starters = [f"P{i}" for i in range(MAX_STARTERS + 1)]
    messages = validate_lineup(starters, [], [])
    assert any("more than 11 starters selected" in message for message in messages)
