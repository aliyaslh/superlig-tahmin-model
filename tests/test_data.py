"""Veri bütünlüğü: fikstür, takım adları, olay dosyası."""
import collections

import tahmin as T


def test_current_season_is_complete_double_round_robin(matches):
    season = [m for m in matches if m["season"] == 2026]
    teams = T.season_teams(matches, 2026)
    assert len(teams) == 18
    assert len(season) == 18 * 17
    home = collections.Counter(m["home"] for m in season)
    away = collections.Counter(m["away"] for m in season)
    assert set(home.values()) == {17} and set(away.values()) == {17}
    pairs = [(m["home"], m["away"]) for m in season]
    assert len(pairs) == len(set(pairs)), "aynı ev-deplasman eşleşmesi iki kez var"


def test_no_raw_name_variants_survive_loading(matches):
    names = {m["home"] for m in matches} | {m["away"] for m in matches}
    assert not names & set(T.NAME_MAP), "NAME_MAP anahtarları normalize edilmemiş"


def test_played_scores_are_valid(matches):
    for m in matches:
        if m["hg"] is not None:
            assert isinstance(m["hg"], int) and isinstance(m["ag"], int)
            assert 0 <= m["hg"] <= 15 and 0 <= m["ag"] <= 15


def test_event_teams_exist_in_data(matches, events):
    names = {m["home"] for m in matches} | {m["away"] for m in matches}
    unknown = sorted({e["team"] for e in events} - names)
    assert not unknown, f"events.json'da veride olmayan takım: {unknown}"
