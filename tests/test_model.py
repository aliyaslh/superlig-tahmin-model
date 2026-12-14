"""Model matematiği: gradyan, skor matrisi, AHP, TOPSIS, ileriye bakmama."""
import copy
import datetime as dt

import numpy as np
import pytest

import tahmin as T


def _capture_objective(monkeypatch, matches, t0, season, cfg):
    cap = {}
    orig = T.minimize

    def spy(fun, x0, **kw):
        cap["f"], cap["x0"] = fun, x0.copy()
        cap["res"] = orig(fun, x0, **kw)
        return cap["res"]

    monkeypatch.setattr(T, "minimize", spy)
    T.fit_strength(matches, t0, season, cfg)
    return cap


@pytest.mark.parametrize("t0,season", [(dt.datetime(2026, 12, 12), 2026), (dt.datetime(2024, 1, 1), 2023)])
def test_gradient_matches_finite_differences(monkeypatch, matches, cfg, t0, season):
    cap = _capture_objective(monkeypatch, matches, t0, season, cfg)
    f = cap["f"]
    rng = np.random.default_rng(0)
    for x in (cap["x0"], cap["res"].x + rng.normal(0, 0.2, cap["x0"].size)):
        _, g = f(x)
        eps = 1e-6
        fd = np.array([(f(x + eps * e)[0] - f(x - eps * e)[0]) / (2 * eps) for e in np.eye(x.size)])
        rel = np.max(np.abs(fd - g)) / max(1.0, np.max(np.abs(fd)))
        assert rel < 1e-5
    assert cap["res"].success


@pytest.mark.parametrize("lh,la,rho", [(1.6, 0.9, -0.05), (0.3, 0.2, -0.2), (4.2, 0.5, 0.1), (1.0, 1.0, 0.0)])
def test_score_matrix_is_a_distribution(lh, la, rho):
    M = T.score_matrix(lh, la, rho)
    assert M.shape == (T.MAXG + 1, T.MAXG + 1)
    assert np.all(M >= 0)
    assert M.sum() == pytest.approx(1.0, abs=1e-12)
    p = T.outcome_probs(M)
    assert p.sum() == pytest.approx(1.0, abs=1e-12)


def test_outcome_orientation_rows_are_home_goals():
    G = T.MAXG + 1
    M = np.zeros((G, G))
    M[3, 1] = 1.0  # ev 3 - deplasman 1
    assert list(T.outcome_probs(M)) == [1.0, 0.0, 0.0]


def test_ahp_weights_and_cr_match_power_iteration(cfg):
    A = np.array(cfg["ahp"]["pairwise"], float)
    w, cr = T.ahp_weights(A)
    v = np.ones(len(A))
    for _ in range(1000):
        v = A @ v
        v /= v.sum()
    lam = (A @ v / v).mean()
    n = len(A)
    cr_ref = (lam - n) / (n - 1) / 1.41
    assert np.allclose(w, v, atol=1e-6)
    assert cr == pytest.approx(cr_ref, abs=1e-6)
    assert cr < 0.10
    assert np.abs(A * A.T - 1).max() < 1e-3  # karşılıklılık


def _topsis_ref(X, w, types):
    V = X / np.linalg.norm(X, axis=0) * w
    best = np.array([V[:, j].max() if t == "benefit" else V[:, j].min() for j, t in enumerate(types)])
    worst = np.array([V[:, j].min() if t == "benefit" else V[:, j].max() for j, t in enumerate(types)])
    dp, dm = np.linalg.norm(V - best, axis=1), np.linalg.norm(V - worst, axis=1)
    return dm / (dp + dm)


def test_topsis_matches_reference_and_cost_direction(cfg):
    w, _ = T.ahp_weights(cfg["ahp"]["pairwise"])
    types = [c["type"] for c in cfg["ahp"]["criteria"]]
    X = np.random.default_rng(1).uniform(1, 5, (18, len(types)))
    C = T.topsis(X, w, types)
    assert np.allclose(C, _topsis_ref(X, w, types))
    assert np.all((C >= 0) & (C <= 1))
    j_cost = types.index("cost")
    X2 = X.copy()
    X2[0, j_cost] += 2
    assert T.topsis(X2, w, types)[0] < C[0]


@pytest.mark.parametrize("season,t0", [(2024, dt.datetime(2025, 1, 13)), (2026, dt.datetime(2026, 10, 19))])
def test_no_lookahead_future_scores_do_not_change_predictions(matches, cfg, season, t0):
    scrub = copy.deepcopy(matches)
    for m in scrub:
        if m["date"] >= t0:
            m["hg"] = m["ag"] = None
    teams = T.season_teams(matches, season)
    A = T.Predictor(matches, t0, season, cfg, use_context=False)
    B = T.Predictor(scrub, t0, season, cfg, use_context=False)
    for h in teams:
        for a in teams:
            if h != a:
                ka, kb = A.components(h, a), B.components(h, a)
                for key in ("bh", "ba", "dT", "Rh", "Ra"):
                    assert ka[key] == kb[key]


def test_match_probabilities_sum_to_one_for_every_branch(matches, cfg, events):
    P = T.Predictor(matches, dt.datetime(2026, 12, 12), 2026, cfg, events)
    r = P.match("Galatasaray", "Fenerbahçe")
    for k in ("base", "perf", "h2h", "final"):
        assert r[k].sum() == pytest.approx(1.0, abs=1e-9)
        assert np.all(r[k] >= 0)
