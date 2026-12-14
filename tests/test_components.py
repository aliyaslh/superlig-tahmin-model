"""Dalların yönü ve etkisi: Dixon-Coles, performans, bağlam, H2H, zaman ağırlığı.
QA mutasyon testinde kaçan davranışları sabitler."""
import copy
import datetime as dt
import math

import numpy as np
import pytest
from scipy.stats import poisson

import run
import tahmin as T

T0 = dt.datetime(2026, 12, 1)


# --------------------------------------------------------------------- Dixon-Coles
@pytest.mark.parametrize("lh,la,rho", [(1.4, 1.1, -0.12), (0.8, 2.0, 0.08)])
def test_score_matrix_matches_dixon_coles_formula(lh, la, rho):
    g = np.arange(T.MAXG + 1)
    ref = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    ref[0, 0] *= 1 - lh * la * rho
    ref[0, 1] *= 1 + lh * rho
    ref[1, 0] *= 1 + la * rho
    ref[1, 1] *= 1 - rho
    ref /= ref.sum()
    assert np.allclose(T.score_matrix(lh, la, rho), ref, atol=1e-14)


def test_rho_zero_is_independent_poisson():
    g = np.arange(T.MAXG + 1)
    ref = np.outer(poisson.pmf(g, 1.3), poisson.pmf(g, 0.9))
    assert np.allclose(T.score_matrix(1.3, 0.9, 0.0), ref / ref.sum(), atol=1e-14)


def _synthetic_league(rho, n=12000, seed=7):
    rng = np.random.default_rng(seed)
    teams = ["A", "B", "C", "D"]
    M = T.score_matrix(1.5, 1.1, rho)
    hg, ag = run.sample_scores(M, rng.random(n))
    start = dt.datetime(2025, 1, 1)
    rows = []
    for i in range(n):
        h, a = rng.choice(4, 2, replace=False)
        rows.append(dict(season=2025, round=1, date=start + dt.timedelta(minutes=i), home=teams[h], away=teams[a],
                         hg=int(hg[i]), ag=int(ag[i])))
    return rows


def test_rho_is_recovered_from_synthetic_data(cfg):
    ms = _synthetic_league(-0.15)
    c = dict(cfg, half_life_days=1e9, ridge=1.0)
    m = T.fit_strength(ms, dt.datetime(2026, 1, 1), 2025, c)
    assert m["rho"] == pytest.approx(-0.15, abs=0.05)
    assert math.exp(m["home"]) == pytest.approx(1.5 / 1.1, rel=0.08)


# --------------------------------------------------------------------- yön testleri
@pytest.fixture(scope="module")
def pred(matches, cfg):
    return T.Predictor(matches, T0, 2026, cfg, use_context=False)


def _lams(P, h, a, **kw):
    return P.lambdas(h, a, **kw)


def test_higher_performance_index_raises_own_and_lowers_opponent_goals(pred):
    h, a = "Konyaspor", "Alanyaspor"
    lh0, la0 = _lams(pred, h, a, gamma_perf=0.2, gamma_h2h=0)
    old = pred.perf["T"][h]
    pred.perf["T"][h] = old + 1.0
    try:
        lh1, la1 = _lams(pred, h, a, gamma_perf=0.2, gamma_h2h=0)
    finally:
        pred.perf["T"][h] = old
    assert lh1 > lh0 and la1 < la0
    assert lh1 / lh0 == pytest.approx(math.exp(0.1), rel=1e-9)
    assert la0 / la1 == pytest.approx(math.exp(0.1), rel=1e-9)


@pytest.mark.parametrize("who,att,deff,expect", [
    ("home", 0.1, 0.0, ("up", "same")),
    ("home", 0.0, 0.1, ("same", "down")),
    ("away", 0.1, 0.0, ("same", "up")),
    ("away", 0.0, 0.1, ("down", "same")),
])
def test_context_adjustment_directions(pred, who, att, deff, expect):
    h, a = "Konyaspor", "Alanyaspor"
    lh0, la0 = _lams(pred, h, a)
    saved = dict(pred.ctx)
    pred.ctx[h if who == "home" else a] = [att, deff]
    try:
        lh1, la1 = _lams(pred, h, a)
    finally:
        pred.ctx.clear(); pred.ctx.update(saved)
    cmp = lambda new, old: "up" if new > old * (1 + 1e-12) else "down" if new < old * (1 - 1e-12) else "same"
    assert (cmp(lh1, lh0), cmp(la1, la0)) == expect


# --------------------------------------------------------------------- bağlam: ileriye bakmama + hoca etkisi
def _event(team, date, **kw):
    e = dict(team=team, type="transfer_in", date=date, att_delta=0.2, def_delta=0.1, note="", verified=False)
    e.update(kw)
    e["date_dt"] = dt.datetime.strptime(e["date"], "%Y-%m-%d")
    return e


def test_future_events_do_not_affect_prediction(matches, cfg):
    fut = [_event("Galatasaray", "2026-12-20"), _event("Fenerbahçe", "2026-12-20", type="coach")]
    a = T.Predictor(matches, T0, 2026, cfg, events=())
    b = T.Predictor(matches, T0, 2026, cfg, events=fut)
    assert b.ctx == a.ctx == {}
    assert b.model["att"] == a.model["att"] and b.model["defn"] == a.model["defn"]


def test_past_event_effect_decays_with_matches_played(matches, cfg):
    cfg = dict(cfg, event_delta_scale=1.0)   # mekanizma açıkken (üretimde kapalı: Adım 6)
    early = T.context_adjust(matches, T0, 2026, [_event("Galatasaray", "2026-08-01")], cfg)
    late = T.context_adjust(matches, T0, 2026, [_event("Galatasaray", "2026-11-25")], cfg)
    assert 0 < early["Galatasaray"][0] < late["Galatasaray"][0] <= 0.2


def test_coach_change_downweights_old_matches(matches, cfg):
    cfg = dict(cfg, coach_prev_factor=0.6)   # mekanizma açıkken (üretimde kapalı: Adım 6)
    coach = [_event("Fenerbahçe", "2026-10-27", type="coach", att_delta=0.0, def_delta=0.0)]
    base = T.fit_strength(matches, T0, 2026, cfg)
    with_coach = T.fit_strength(matches, T0, 2026, cfg, events=coach)
    neutral = T.fit_strength(matches, T0, 2026, dict(cfg, coach_prev_factor=1.0), events=coach)
    assert with_coach["att"]["Fenerbahçe"] != pytest.approx(base["att"]["Fenerbahçe"], abs=1e-6)
    assert neutral["att"]["Fenerbahçe"] == pytest.approx(base["att"]["Fenerbahçe"], abs=1e-9)


# --------------------------------------------------------------------- H2H ve zaman ağırlığı
def test_h2h_shrinkage_formula(pred, cfg):
    h, a = "Galatasaray", "Fenerbahçe"
    raw = T.h2h_branch(pred.h2hix, T0, h, a, pred.model, dict(cfg, h2h_shrink=0.0))
    shr = T.h2h_branch(pred.h2hix, T0, h, a, pred.model, dict(cfg, h2h_shrink=3.0))
    assert raw["n"] > 5
    assert shr["R_h"] == pytest.approx(raw["R_h"] * raw["sw"] / (raw["sw"] + 3.0), rel=1e-9)


def test_h2h_without_history_is_neutral(pred, cfg):
    r = T.h2h_branch(pred.h2hix, T0, "Amedspor", "NoSuchTeam", pred.model, cfg)
    assert r["n"] == 0 and r["R_h"] == 0 and r["R_a"] == 0


def test_half_life_controls_weight_of_old_matches(matches, cfg):
    short = T.fit_strength(matches, T0, 2026, dict(cfg, half_life_days=60))
    long = T.fit_strength(matches, T0, 2026, dict(cfg, half_life_days=5000))
    diff = max(abs(short["att"][t] - long["att"][t]) for t in T.season_teams(matches, 2026))
    assert diff > 0.05


# --------------------------------------------------------------------- TOPSIS ölçek değişmezliği
def test_performance_index_invariant_to_shifting_a_kpi(matches, cfg, monkeypatch):
    model = T.fit_strength(matches, T0, 2026, cfg)
    base = T.performance_index(matches, T0, 2026, model, cfg)
    orig = T.team_kpis

    def shifted(*a, **k):
        teams, rows, st = orig(*a, **k)
        rows = {t: dict(r, gd=r["gd"] - 5.0, rating=r["rating"] + 3.0) for t, r in rows.items()}
        return teams, rows, st

    monkeypatch.setattr(T, "team_kpis", shifted)
    moved = T.performance_index(matches, T0, 2026, model, cfg)
    for t in base["teams"]:
        assert moved["C"][t] == pytest.approx(base["C"][t], abs=1e-9)


def test_event_delta_scale_zero_disables_context(matches, cfg):
    ev = [_event("Galatasaray", "2026-11-25")]
    on = T.context_adjust(matches, T0, 2026, ev, dict(cfg, event_delta_scale=1.0))
    off = T.context_adjust(matches, T0, 2026, ev, dict(cfg, event_delta_scale=0.0))
    assert any(abs(x) > 0 for x in on["Galatasaray"])
    assert off["Galatasaray"] == [0.0, 0.0]
