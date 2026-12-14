"""Adım 5: ikili averaj, parametre belirsizliği, maç önemi, sezon başı modu."""
import datetime as dt
import json
import os

import numpy as np
import pytest

import run
import tahmin as T

_ORIG_CFG = T.load_config


def _table(pts, gf, ga, hp=None, hgd=None, rnd=None):
    pts, gf, ga = (np.array([x], float) for x in (pts, gf, ga))
    n = pts.shape[1]
    HP = np.zeros((1, n, n)) if hp is None else np.array([hp], float)
    HGD = np.zeros((1, n, n)) if hgd is None else np.array([hgd], float)
    rnd = np.zeros((1, n)) if rnd is None else np.array([rnd], float)
    return run.rank_table(pts, gf, ga, HP, HGD, rnd)[0]


def test_head_to_head_beats_goal_difference():
    # A ve B 50 puan; B'nin genel averajı çok daha iyi ama A ikili maçlarda üstün
    hp = [[0, 4, 0], [1, 0, 0], [0, 0, 0]]
    hgd = [[0, 2, 0], [-2, 0, 0], [0, 0, 0]]
    pos = _table([50, 50, 40], [40, 70, 30], [30, 20, 30], hp, hgd)
    assert pos.tolist() == [0, 1, 2]


def test_head_to_head_goal_difference_when_points_equal():
    hp = [[0, 3, 0], [3, 0, 0], [0, 0, 0]]          # birer galibiyet
    hgd = [[0, -1, 0], [1, 0, 0], [0, 0, 0]]        # B: 3-0 / 1-2 gibi, ikili averaj B lehine
    pos = _table([50, 50, 40], [60, 40, 30], [20, 30, 30], hp, hgd)
    assert pos.tolist() == [1, 0, 2]


def test_general_goal_difference_then_goals_then_lot():
    pos = _table([50, 50, 50], [40, 50, 45], [20, 30, 25])   # averajlar 20, 20, 20; gol 40, 50, 45
    assert pos.tolist() == [2, 0, 1]
    pos = _table([50, 50], [40, 40], [20, 20], rnd=[0.1, 0.9])
    assert pos.tolist() == [1, 0]


def test_three_way_mini_table_ignores_games_against_others():
    # A, B, C 60 puan; D 30. A'nın D'ye karşı çok puanı mini tabloya girmemeli
    hp = [[0, 0, 3, 6], [6, 0, 0, 0], [3, 3, 0, 0], [0, 0, 0, 0]]
    pos = _table([60, 60, 60, 30], [50, 50, 50, 20], [20, 20, 20, 50], hp)
    # mini tablo: A 3, B 6, C 6 -> B ve C önde (genel averaj eşit, kura sıfır: indeks sırası korunur)
    assert pos[0] == 2 and set(pos[1:3].tolist()) == {0, 1} and pos[3] == 3


def test_importance_stratified_removes_strength_confounding():
    """İki parametre grubu: güçlü grupta takım hem çok kazanır hem şampiyon olur. Grup içinde maçın etkisi yok.
    Gruplamasız fark büyük görünür, grup içi ortalama ~0 olmalı."""
    rng = np.random.default_rng(0)
    N = 40000
    grp = np.arange(N) % 2
    res = np.where(rng.random(N) < np.where(grp == 1, 0.8, 0.2), 0, 2).astype(np.int8)
    champ = rng.random(N) < np.where(grp == 1, 0.7, 0.1)
    pos = np.where(champ, 0, 5)[:, None].repeat(2, 1)
    naive = run.match_importance(res, pos, 0, 1, 18, 4, 3)
    strat = run.match_importance(res, pos, 0, 1, 18, 4, 3, grp)
    assert naive["home"]["title"][0] - naive["home"]["title"][2] > 0.3
    assert abs(strat["home"]["title"][0] - strat["home"]["title"][2]) < 0.03


def test_importance_detects_real_effect():
    rng = np.random.default_rng(1)
    N = 20000
    res = rng.integers(0, 3, N).astype(np.int8)
    champ = np.where(res == 0, rng.random(N) < 0.6, rng.random(N) < 0.2)
    pos = np.where(champ, 0, 3)[:, None].repeat(2, 1)
    x = run.match_importance(res, pos, 0, 1, 18, 4, 3, np.arange(N) % 10)
    assert x["home"]["title"][0] == pytest.approx(0.6, abs=0.03)
    assert x["home"]["title"][2] == pytest.approx(0.2, abs=0.03)
    assert x["home_swing"] == pytest.approx(0.4, abs=0.04)


def _toy_matches(n_rounds=12, seed=0):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(6)]
    strength = np.linspace(-0.4, 0.4, 6)
    ms, d = [], dt.datetime(2024, 8, 1)
    for season in (2024, 2025):
        for r in range(n_rounds):
            for i in range(0, 6, 2):
                h, a = (i + r) % 6, (i + r + 1 + 2 * (r % 2)) % 6
                if h == a:
                    continue
                lh, la = np.exp(0.3 + strength[h] - strength[a]), np.exp(0.05 + strength[a] - strength[h])
                ms.append(dict(date=d, season=season, round=r + 1, home=teams[h], away=teams[a],
                               hg=int(rng.poisson(lh)), ag=int(rng.poisson(la))))
            d += dt.timedelta(days=7)
    return ms


def test_laplace_covariance_is_valid_and_shrinks_with_ridge():
    ms = _toy_matches()
    cfg = dict(T.load_config(), half_life_days=365, ridge=1.0)
    m = T.fit_strength(ms, dt.datetime(2026, 1, 1), 2025, cfg)
    sd = np.sqrt(np.diag(m["cov"]))
    assert np.all(np.isfinite(sd)) and np.all(sd > 0)
    # daha fazla veri ya da daha güçlü ridge belirsizliği küçültür
    m2 = T.fit_strength(ms, dt.datetime(2026, 1, 1), 2025, dict(cfg, ridge=20.0))
    assert np.sqrt(np.diag(m2["cov"]))[2:].mean() < sd[2:].mean()
    # simetrik ve pozitif tanımlı
    assert np.allclose(m["cov"], m["cov"].T, atol=1e-10)
    assert np.linalg.eigvalsh(m["cov"]).min() > 0


def test_param_draws_center_on_estimate():
    ms = _toy_matches()
    cfg = dict(T.load_config(), half_life_days=365, ridge=1.0)
    P = T.Predictor(ms, dt.datetime(2026, 1, 1), 2025, cfg, use_context=False)
    D = P.param_draws(4000, np.random.default_rng(0))
    att = np.array([d["att"]["T5"] for d in D])
    assert att.mean() == pytest.approx(P.model["att"]["T5"], abs=0.02)
    assert att.std() == pytest.approx(np.sqrt(P.model["cov"][2 + P.model["idx"]["T5"], 2 + P.model["idx"]["T5"]]), rel=0.1)


@pytest.mark.slow
def test_preseason_mode_runs_without_played_matches(tmp_path, monkeypatch):
    ms = T.load_matches()
    stripped = [dict(m, hg=None, ag=None) if m["season"] == 2026 else m for m in ms]
    monkeypatch.setattr(T, "load_matches", lambda *a, **k: stripped)
    monkeypatch.setattr(T, "load_config", lambda *a, **k: dict(_ORIG_CFG(), n_sims=2000, param_draws=20))
    first = min(m["date"] for m in ms if m["season"] == 2026)
    run.main(out_dir=str(tmp_path), now=first - dt.timedelta(days=3))
    d = json.load(open(os.path.join(tmp_path, "predictions.json"), encoding="utf-8"))
    assert d["preseason"] and d["n_played"] == 0 and d["n_remaining"] == 306
    assert d["fit_date"] < first.strftime("%Y-%m-%d %H:%M")      # model ilk maçtan önce kurulur
    assert all(t["pts"] == 0 for t in d["teams"])
    assert sum(t["p_title"] for t in d["teams"]) == pytest.approx(1)
    # yükselen takımların ortalama düşme olasılığı diğerlerinden yüksek olmalı
    prev = set(T.season_teams(ms, 2025))
    up = [t["p_releg"] for t in d["teams"] if t["key"] not in prev]
    stay = [t["p_releg"] for t in d["teams"] if t["key"] in prev]
    assert np.mean(up) > np.mean(stay)


@pytest.mark.slow
def test_hot_simulation_widens_points_spread(tmp_path, monkeypatch):
    last = max(m["date"] for m in T.load_matches() if m["season"] == 2026 and m["hg"] is not None)
    spread = {}
    for K in (0, 100):
        monkeypatch.setattr(T, "load_config", lambda *a, K=K, **k: dict(_ORIG_CFG(), n_sims=6000, param_draws=K))
        out = tmp_path / str(K)
        run.main(out_dir=str(out), now=last + dt.timedelta(hours=3))
        d = json.load(open(out / "predictions.json", encoding="utf-8"))
        spread[K] = np.mean([t["pts_p90"] - t["pts_p10"] for t in d["teams"]])
        assert all(k["swing"] >= 0 for k in d["key_matches"])
    assert spread[100] > spread[0]


def test_importance_away_side_orientation():
    """Deplasman takımı için 'kazanırsa' = sonuç 2. Deplasman kazandığında şampiyon olan senaryo."""
    rng = np.random.default_rng(3)
    N = 20000
    res = rng.integers(0, 3, N).astype(np.int8)
    champ_away = np.where(res == 2, rng.random(N) < 0.7, rng.random(N) < 0.1)
    pos = np.stack([np.full(N, 5), np.where(champ_away, 0, 5)], 1)
    x = run.match_importance(res, pos, 0, 1, 18, 4, 3)
    assert x["away"]["title"][0] == pytest.approx(0.7, abs=0.03)    # kazanırsa
    assert x["away"]["title"][2] == pytest.approx(0.1, abs=0.03)    # kaybederse
