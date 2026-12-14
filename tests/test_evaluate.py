"""Adım 3 değerlendirme aracının doğruluğu: ölçütler, kalibrasyon, bootstrap ve iç içe seçimde sızıntı olmaması."""
import copy

import numpy as np
import pytest

import evaluate as E
from backtest import rps


def test_metrics_match_hand_computation():
    P = np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
    o = np.array([0, 1])
    m = E.metrics(P, o)
    assert m["rps"] == pytest.approx((rps(P[0], 0) + rps(P[1], 1)) / 2)
    assert m["logloss"] == pytest.approx(-(np.log(0.5) + np.log(0.3)) / 2)
    assert m["brier"] == pytest.approx(((0.5 ** 2 + 0.3 ** 2 + 0.2 ** 2) + (0.2 ** 2 + 0.7 ** 2 + 0.5 ** 2)) / 2)
    assert m["accuracy"] == 0.5


def test_rps_each_matches_backtest_rps():
    rng = np.random.default_rng(1)
    P = rng.dirichlet([2, 2, 2], 50)
    o = rng.integers(0, 3, 50)
    assert np.allclose(E.rps_each(P, o), [rps(p, k) for p, k in zip(P, o)])


def test_temperature_scaling_direction():
    p = np.array([0.6, 0.25, 0.15])
    assert np.allclose(E.temper(p, 1.0), p)
    soft, sharp = E.temper(p, 1.5), E.temper(p, 0.7)
    assert soft.max() < p.max() < sharp.max()
    assert soft.sum() == pytest.approx(1) and sharp.sum() == pytest.approx(1)


def test_perfectly_calibrated_forecasts_have_small_ece():
    rng = np.random.default_rng(3)
    P = rng.dirichlet([3, 2, 3], 20000)
    o = np.array([rng.choice(3, p=p) for p in P])
    assert E.reliability(P, o)[1] < 0.01
    overconf = E.temper(P, 0.5)
    assert E.reliability(overconf, o)[1] > 0.03


def test_draw_calibration_reports_rates():
    P = np.array([[0.4, 0.3, 0.3]] * 4)
    o = np.array([1, 1, 0, 2])
    d = E.draw_calibration(P, o)
    assert d["mean_pred"] == pytest.approx(0.3) and d["observed"] == pytest.approx(0.5)


def test_block_bootstrap_detects_clear_difference_and_sign():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(40), 9)
    a = rng.normal(0.19, 0.05, g.size)
    better = E.block_bootstrap_diff(a - 0.02, a, g)
    same = E.block_bootstrap_diff(a + rng.normal(0, 1e-4, g.size), a, g)
    assert better["significant"] and better["ci95"][1] < 0 and better["mean"] == pytest.approx(-0.02)
    assert not same["significant"]


def _toy_rows():
    rng = np.random.default_rng(5)
    rows = []
    for s in (2021, 2022, 2023):
        for H in (120, 180):
            for i in range(60):
                bh, ba = rng.normal(0.3, 0.3), rng.normal(0.0, 0.3)
                rows.append(dict(H=H, L=3.0, s=s, wk=f"w{i // 9}", o=int(rng.integers(0, 3)), rho=-0.05,
                                 bh=bh, ba=ba, dT=float(rng.normal()), Rh=0.0, Ra=0.0, pi=float(bh - ba)))
    return rows


def test_nested_selection_does_not_look_at_test_season():
    rows = _toy_rows()
    a = E.evaluate(rows, test_seasons=[2023], n_boot=50)
    tampered = copy.deepcopy(rows)
    for r in tampered:
        if r["s"] == 2023:
            r["o"] = 2 - r["o"]           # test sezonunun sonuçlarını boz
    b = E.evaluate(tampered, test_seasons=[2023], n_boot=50)
    assert a["choices"] == b["choices"]       # seçim yalnızca önceki sezonlara bakıyor
    assert a["metrics"]["base"]["rps"] != b["metrics"]["base"]["rps"]


def test_evaluate_uses_only_chosen_half_life_rows():
    rows = _toy_rows()
    res = E.evaluate(rows, test_seasons=[2023], n_boot=50)
    assert res["n"] == 60


def test_selection_receives_only_earlier_seasons(monkeypatch):
    seen = []
    real = E.select

    def spy(train):
        seen.append({r["s"] for r in train})
        return real(train)

    monkeypatch.setattr(E, "select", spy)
    E.evaluate(_toy_rows(), test_seasons=[2022, 2023], n_boot=20)
    assert seen == [{2021}, {2021, 2022}]


# --- Adım 4: pi-rating ve sıralı lojistik
def test_pi_ratings_have_no_lookahead_and_update_direction():
    import datetime as dt
    import tahmin as T
    d = lambda k: dt.datetime(2025, 1, 1) + dt.timedelta(days=k)
    ms = [dict(date=d(i), home=h, away=a, hg=hg, ag=ag) for i, (h, a, hg, ag) in enumerate(
        [("A", "B", 3, 0), ("C", "D", 1, 1), ("A", "C", 2, 0), ("B", "D", 0, 1)] * 3)]
    pre, R = T.pi_ratings(ms)
    assert pre[T.match_key(ms[0])] == 0.0                       # ilk maç: hiç bilgi yok
    later = [dict(m) for m in ms]
    later[-1]["hg"], later[-1]["ag"] = 9, 0                     # son maçın skorunu değiştir
    pre2, _ = T.pi_ratings(later)
    assert all(pre[k] == pre2[k] for k in pre)                  # maç öncesi değerler etkilenmez
    assert R["A"][0] > 0 > R["B"][0]                            # kazanan yükselir, kaybeden düşer


def test_ordered_logit_recovers_direction_and_sums_to_one():
    import tahmin as T
    rng = np.random.default_rng(2)
    g = rng.normal(0, 1, 4000)
    true = T.ordered_logit_probs(g, [1.2, -0.7, 1.1])
    o = np.array([rng.choice(3, p=p / p.sum()) for p in true])
    par = T.fit_ordered_logit(g, o)
    P = T.ordered_logit_probs(g, par)
    assert np.allclose(P.sum(1), 1, atol=1e-6)
    assert par[0] == pytest.approx(1.2, abs=0.15)
    assert P[g.argmax()][0] > P[g.argmin()][0]                  # büyük beklenen fark -> ev sahibi favori


def test_production_choice_disables_unproven_branches():
    rows = _toy_rows()
    res = E.evaluate(rows, test_seasons=[2023], n_boot=50)
    res["diff_rps"]["combined_vs_base"] = dict(mean=-0.001, ci95=[-0.003, 0.001], significant=False)
    assert E.production_choice(rows, res)["gamma_perf"] == 0.0
    res["diff_rps"]["combined_vs_base"] = dict(mean=-0.004, ci95=[-0.006, -0.002], significant=True)
    assert E.production_choice(rows, res)["gamma_perf"] == E.select(rows)["gp"]


def test_production_choice_uses_significance_not_raw_choice(monkeypatch):
    rows = _toy_rows()
    res = E.evaluate(rows, test_seasons=[2023], n_boot=50)
    monkeypatch.setattr(E, "select", lambda r: dict(H=120, L=3.0, gp=0.1, gh=0.15, temp=1.0, w=1.0))
    res["diff_rps"]["combined_vs_base"] = dict(mean=-0.001, ci95=[-0.003, 0.001], significant=False)
    p = E.production_choice(rows, res)
    assert p["gamma_perf"] == 0.0 and p["gamma_h2h"] == 0.0 and p["half_life_days"] == 120
    res["diff_rps"]["combined_vs_base"]["significant"] = True
    p = E.production_choice(rows, res)
    assert p["gamma_perf"] == 0.1 and p["gamma_h2h"] == 0.15


def test_pi_ratings_separate_home_and_away_strength():
    import datetime as dt
    import tahmin as T
    ms, k = [], 0
    for _ in range(15):
        for opp in ("B", "C", "D"):
            ms.append(dict(date=dt.datetime(2025, 1, 1) + dt.timedelta(days=k), home="A", away=opp, hg=3, ag=0)); k += 1
            ms.append(dict(date=dt.datetime(2025, 1, 1) + dt.timedelta(days=k), home=opp, away="A", hg=3, ag=0)); k += 1
    pre, R = T.pi_ratings(ms)
    assert R["A"][0] > 0 > R["A"][1]                      # evinde güçlü, deplasmanda zayıf
    assert pre[T.match_key(ms[-2])] > 0.5 and pre[T.match_key(ms[-1])] > 0.5   # A evinde favori, deplasmanda rakip favori


# --- Adım 6: hoca değişikliği değerlendirmesi
def test_dedupe_coach_events_merges_close_pairs():
    import datetime as dt
    d = lambda s: dt.datetime.strptime(s, "%Y-%m-%d")
    ev = [dict(team="A", date_dt=d("2025-01-01")), dict(team="A", date_dt=d("2025-01-10")),
          dict(team="A", date_dt=d("2025-03-01")), dict(team="B", date_dt=d("2025-01-05"))]
    out = E.dedupe_coach_events(ev)
    assert [(e["team"], e["date_dt"].day, e["date_dt"].month) for e in out] == [("A", 1, 1), ("B", 5, 1), ("A", 1, 3)]


def test_evaluate_coach_selects_factor_from_earlier_seasons_only():
    rng = np.random.default_rng(5)
    rows = []
    n_of = {s: (30 if s < 2023 else 300) for s in E.SEASONS}   # test sezonları kalabalık: sızıntı seçimi değiştirir
    for s in E.SEASONS:
        for i in range(n_of[s]):
            o = int(rng.integers(0, 3))
            for f in E.COACH_FACTORS:
                good = (f == 0.4) if s < 2023 else (f == 1.0)   # 2023'ten itibaren iyi olan değişiyor
                p = np.full(3, 0.1); p[o] = 0.8
                p = p if good else np.array([1 / 3] * 3)
                rows.append(dict(f=f, s=s, wk=f"w{i // 9}", o=o, p=p.tolist(), recent=bool(i % 2)))
    r = E.evaluate_coach(rows, test_seasons=[2023, 2025], n_boot=50)
    assert r["chosen"][2023] == 0.4      # yalnız 2021-22 görülür; 2023 görülseydi 1.0 seçilirdi
    assert r["chosen"][2025] == 1.0      # 2023-24 artık eğitimde
    assert r["n"] == 600
