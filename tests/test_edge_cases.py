"""Kenar durumlar. İlk üçü Adım 1 öncesi çöküyordu (QA bulgusu B5)."""
import copy
import datetime as dt
import json

import numpy as np
import pytest

import tahmin as T


# --- B5a: veri yokken açık hata
def test_no_played_matches_raises_clear_error(matches, cfg):
    with pytest.raises(ValueError, match="oynanmış maç yok"):
        T.fit_strength(matches, dt.datetime(2019, 1, 1), 2019, cfg)


def test_unknown_season_raises_clear_error(matches, cfg):
    with pytest.raises(ValueError, match="sezon"):
        T.fit_strength(matches, dt.datetime(2026, 12, 12), 2031, cfg)


# --- B5b: eksik alanlı / tarihsiz olay uyarı verir, çökmez
def test_incomplete_event_warns_and_gets_defaults(tmp_path):
    p = tmp_path / "events.json"
    p.write_text(json.dumps({"events": [
        {"team": "Galatasaray", "type": "coach"},
        {"team": "Fenerbahçe", "type": "transfer_in", "date": "2026-09-01", "att_delta": 0.02},
    ]}), encoding="utf-8")
    with pytest.warns(UserWarning):
        ev = T.load_events(str(p))
    assert ev[0]["date_dt"] is None
    assert ev[0]["att_delta"] == 0.0 and ev[0]["def_delta"] == 0.0 and ev[0]["note"] == "" and ev[0]["verified"] is False
    assert ev[1]["def_delta"] == 0.0 and ev[1]["att_delta"] == 0.02
    assert ev[1]["date_dt"] == dt.datetime(2026, 9, 1)


def test_event_without_team_or_type_is_skipped(tmp_path):
    p = tmp_path / "events.json"
    p.write_text(json.dumps({"events": [
        {"type": "coach", "date": "2026-09-01"},
        {"team": "Galatasaray", "date": "2026-09-01"},
        {"team": "Galatasaray", "type": "coach", "date": "2026-09-01", "att_delta": 0, "def_delta": 0,
         "note": "", "verified": False},
    ]}), encoding="utf-8")
    with pytest.warns(UserWarning, match="zorunlu"):
        ev = T.load_events(str(p))
    assert len(ev) == 1 and ev[0]["team"] == "Galatasaray"


def test_badly_formatted_date_is_not_used(tmp_path):
    p = tmp_path / "events.json"
    p.write_text(json.dumps({"events": [{"team": "Galatasaray", "type": "coach", "date": "01.09.2026",
                                         "att_delta": 0, "def_delta": 0, "note": "", "verified": False}]}),
                 encoding="utf-8")
    with pytest.warns(UserWarning, match="YYYY-AA-GG"):
        ev = T.load_events(str(p))
    assert ev[0]["date_dt"] is None


def test_complete_events_file_loads_without_warnings(recwarn):
    T.load_events()
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_export_event_rows_tolerate_missing_fields():
    import export_dash
    rows = export_dash.event_rows([{"team": "Galatasaray", "team_name": "Galatasaray", "type": "coach"}])
    assert rows[0]["date"] is None and rows[0]["att_delta"] == 0 and rows[0]["verified"] == "Hayır"


# --- B5c: ertelenmiş maç "sıradaki maç" sayılmaz
def test_postponed_rule_has_grace_period():
    import run
    now = dt.datetime(2026, 12, 12, 15, 0)
    assert run.is_postponed(dt.datetime(2026, 12, 9, 17, 0), now)
    assert not run.is_postponed(dt.datetime(2026, 12, 12, 10, 30), now)   # bugün oynandı, skor gelmedi
    assert not run.is_postponed(dt.datetime(2026, 12, 11, 17, 0), now)    # dün akşam, tolerans içinde
    assert not run.is_postponed(dt.datetime(2026, 12, 20, 17, 0), now)


def test_postponed_match_is_not_next():
    import run
    rem = [dict(opp="A", postponed=True), dict(opp="B", postponed=False), dict(opp="C", postponed=False)]
    assert run.pick_next(rem)["opp"] == "B"
    assert run.pick_next([dict(opp="A", postponed=True)]) is None
    assert run.pick_next([]) is None


# --- mevcut davranışı belgeleyen kenar durumlar (zaten çalışıyordu)
def test_first_week_of_season_predicts(matches, cfg, events):
    P = T.Predictor(matches, dt.datetime(2026, 8, 10), 2026, cfg, events)
    r = P.match("Galatasaray", "Çorum")
    assert r["final"].sum() == pytest.approx(1.0)


def test_team_without_history_gets_promoted_prior(matches, cfg):
    m2 = copy.deepcopy(matches)
    for m in m2:
        if m["season"] == 2026:
            for side in ("home", "away"):
                if m[side] == "Amedspor":
                    m[side] = "YeniFK"
    P = T.Predictor(m2, dt.datetime(2026, 8, 10), 2026, cfg, use_context=False)
    assert P.model["att"]["YeniFK"] == pytest.approx(cfg["promoted_prior"]["att"], abs=0.01)
    assert P.perf["kpis"]["YeniFK"]["prior"] == pytest.approx(cfg["missing_prior_ppg"])


def test_unknown_team_raises(matches, cfg):
    P = T.Predictor(matches, dt.datetime(2026, 12, 1), 2026, cfg, use_context=False)
    with pytest.raises(KeyError):
        P.match("Yok FK", "Galatasaray")


def test_undated_event_is_ignored_in_context(matches, cfg, events):
    extra = copy.deepcopy(events) + [dict(team="Galatasaray", type="coach", att_delta=0.5, def_delta=0.0,
                                         note="", verified=False, date=None, date_dt=None)]
    a = T.Predictor(matches, dt.datetime(2026, 12, 1), 2026, cfg, events).ctx
    b = T.Predictor(matches, dt.datetime(2026, 12, 1), 2026, cfg, extra).ctx
    assert a == b


# --- Adım 2: olay şeması
def _load_one(tmp_path, ev):
    p = tmp_path / "events.json"
    p.write_text(json.dumps({"events": [ev]}), encoding="utf-8")
    return T.load_events(str(p))


BASE_EV = dict(team="Galatasaray", type="transfer_in", date="2026-09-01", att_delta=0.02, def_delta=0.0,
               note="", verified=False)


@pytest.mark.parametrize("patch,msg", [
    (dict(type="hoca"), "bilinmeyen type"),
    (dict(att_delta=0.9), "att_delta"),
    (dict(def_delta="0.1"), "def_delta"),
    (dict(type="coach", att_delta=0.05), "coach olayında delta 0"),
    (dict(date_precision="roughly"), "date_precision"),
])
def test_schema_rejects_bad_event(tmp_path, patch, msg):
    with pytest.warns(UserWarning, match=msg):
        ev = _load_one(tmp_path, dict(BASE_EV, **patch))
    assert ev == []


def test_schema_warns_verified_without_source(tmp_path):
    with pytest.warns(UserWarning, match="source yok"):
        ev = _load_one(tmp_path, dict(BASE_EV, verified=True))
    assert len(ev) == 1


def test_schema_warns_duplicate_coach_change(tmp_path):
    p = tmp_path / "events.json"
    c = dict(team="Fenerbahçe", type="coach", att_delta=0, def_delta=0, note="", verified=False)
    p.write_text(json.dumps({"events": [dict(c, date="2026-10-27"), dict(c, date="2026-11-03")]}), encoding="utf-8")
    with pytest.warns(UserWarning, match="iki coach olayı"):
        ev = T.load_events(str(p))
    assert len(ev) == 2


def test_real_events_file_follows_rules():
    ev = T.load_events()
    teams = T.season_teams(T.load_matches(), 2026)
    for e in ev:
        assert e["team"] in teams and e["date_dt"] is not None
        if e["verified"]:
            assert e["source"].startswith("http")
        if e["type"] == "coach":
            assert e.get("new_coach") and e["att_delta"] == 0 == e["def_delta"]
