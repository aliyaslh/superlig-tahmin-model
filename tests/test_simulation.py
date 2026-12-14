"""Monte Carlo: örnekleme yönü, dağılım uyumu, tam sezon tutarlılığı."""
import json
import os

import numpy as np
import pytest

import tahmin as T


def _sample(M, n, seed):
    import run
    return run.sample_scores(M, np.random.default_rng(seed).random(n))


def test_sampling_orientation():
    G = T.MAXG + 1
    M = np.zeros((G, G))
    M[3, 1] = 1.0
    hg, ag = _sample(M, 500, 0)
    assert set(zip(hg.tolist(), ag.tolist())) == {(3, 1)}


def test_sampling_matches_score_matrix():
    M = T.score_matrix(1.6, 0.9, -0.05)
    hg, ag = _sample(M, 200_000, 1)
    G = T.MAXG + 1
    emp = np.bincount(hg * G + ag, minlength=G * G).reshape(G, G) / len(hg)
    assert np.abs(emp - M).max() < 3e-3


@pytest.mark.slow
def test_full_season_simulation_is_consistent(tmp_path):
    import datetime as dt
    import run
    last = max(m["date"] for m in T.load_matches() if m["season"] == 2026 and m["hg"] is not None)
    run.main(out_dir=str(tmp_path), now=last + dt.timedelta(hours=3))  # saate bağlı olmasın
    d = json.load(open(os.path.join(tmp_path, "predictions.json"), encoding="utf-8"))
    pd = np.array([t["pos_dist"] for t in d["teams"]])
    assert np.allclose(pd.sum(1), 1, atol=2e-3)
    assert np.allclose(pd.sum(0), 1, atol=2e-3)
    assert sum(t["p_title"] for t in d["teams"]) == pytest.approx(1, abs=1e-9)
    assert sum(t["p_releg"] for t in d["teams"]) == pytest.approx(d["relegation_spots"], abs=1e-9)
    for t in d["teams"]:
        assert t["pts"] + t["xpts_remaining"] == pytest.approx(t["exp_pts"], abs=0.5)
        assert t["pts_p10"] <= t["exp_pts"] <= t["pts_p90"]
    assert sum(len(t["remaining"]) for t in d["teams"]) == 2 * d["n_remaining"]
    assert d["n_played"] + d["n_remaining"] == 306
    assert not any(r["postponed"] for t in d["teams"] for r in t["remaining"])


@pytest.mark.slow
def test_postponed_flags_in_full_run(tmp_path):
    """10 gün veri gelmemiş gibi: tarihi 1 günden eskiye düşen skorsuz maçlar ertelenmiş sayılır,
    'sıradaki maç' onlardan seçilmez."""
    import datetime as dt
    import run
    ms = T.load_matches()
    last = max(m["date"] for m in ms if m["season"] == 2026 and m["hg"] is not None)
    now = last + dt.timedelta(days=10)
    run.main(out_dir=str(tmp_path), now=now)
    d = json.load(open(os.path.join(tmp_path, "predictions.json"), encoding="utf-8"))
    flagged = [r for t in d["teams"] for r in t["remaining"] if r["postponed"]]
    expected = [m for m in ms if m["season"] == 2026 and m["hg"] is None and m["date"] < now - dt.timedelta(days=1)]
    assert len(flagged) == 2 * len(expected) > 0
    for t in d["teams"]:
        if t["next"] is not None:
            assert not t["next"]["postponed"]
