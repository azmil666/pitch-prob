from src.data.clean_data import normalize_team
from src.predictions.tracker import _make_match_id


def test_normalize_team_maps_known_api_names():
    assert normalize_team("Arsenal FC") == "Arsenal"
    assert normalize_team("Wolverhampton Wanderers FC") == "Wolves"
    assert normalize_team("Coventry City FC") == "Coventry"


def test_normalize_team_passes_through_unknown_names():
    assert normalize_team("Some Unmapped FC") == "Some Unmapped FC"


def test_make_match_id_uses_day_and_teams():
    assert _make_match_id("2026-12-05T15:00:00Z", "Arsenal", "Chelsea") == (
        "2026-12-05_Arsenal_vs_Chelsea"
    )
