"""Geriye dönük test: her hafta yalnızca o tarihten önceki verilerle model kurulur, o haftanın
maçları tahmin edilir. Yarı ömür, performans ve H2H ağırlıkları RPS'yi (ranked probability score,
düşük = iyi) en aza indirecek şekilde seçilir ve config_calibrated.json'a yazılır.

Kullanım: python backtest.py
"""
import itertools
import json
import math
import os
import datetime as dt

import numpy as np

import tahmin as T

SEASONS = [2023, 2024, 2025, 2026]
HALF_LIVES = [120, 180, 240, 365, 540]
GP = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
GH = [0.0, 0.15, 0.30, 0.50, 0.75]
BETA = [0.15, 0.25, 0.35, 0.50, 0.70]


def rps(p, o):
    c = np.cumsum(p)[:2]
    e = np.cumsum(np.eye(3)[o])[:2]
    return float(((c - e) ** 2).sum() / 2)


def main():
    ms = T.load_matches()
    base_cfg = T.load_config(prefer_calibrated=False)
    today = dt.datetime.now()
    rows = []  # her tahmin edilen maç için bileşenler
    for H in HALF_LIVES:
        cfg = dict(base_cfg, half_life_days=H)
        for s in SEASONS:
            sm = [m for m in ms if m["season"] == s and m["hg"] is not None and m["date"] < today]
            weeks = sorted({(m["date"] - dt.timedelta(days=m["date"].weekday())).date() for m in sm})
            for wk in weeks:
                t0 = dt.datetime.combine(wk, dt.time())
                t1 = t0 + dt.timedelta(days=7)
                tgt = [m for m in sm if t0 <= m["date"] < t1]
                P = T.Predictor(ms, t0, s, cfg, events=(), use_context=False)
                for m in tgt:
                    k = P.components(m["home"], m["away"])
                    o = 0 if m["hg"] > m["ag"] else 1 if m["hg"] == m["ag"] else 2
                    rows.append(dict(H=H, s=s, o=o, mu=P.model["mu"], home=P.model["home"],
                                     rho=P.model["rho"], wdl=k["h2h"]["wdl"], sw=k["h2h"]["sw"],
                                     **{x: k[x] for x in ("bh", "ba", "dT", "Rh", "Ra")}))
        print("H", H, "tamam", sum(r["H"] == H for r in rows), "maç")

    def score(H, gp, gh):
        tot = []
        for r in rows:
            if r["H"] != H:
                continue
            lh = math.exp(r["bh"] + gp * r["dT"] + gh * r["Rh"])
            la = math.exp(r["ba"] - gp * r["dT"] + gh * r["Ra"])
            tot.append(rps(T.outcome_probs(T.score_matrix(lh, la, r["rho"])), r["o"]))
        return float(np.mean(tot))

    res = {}
    for H in HALF_LIVES:
        res[(H, 0.0, 0.0)] = score(H, 0, 0)
    bestH = min(HALF_LIVES, key=lambda H: res[(H, 0.0, 0.0)])
    for gp, gh in itertools.product(GP, GH):
        res[(bestH, gp, gh)] = score(bestH, gp, gh)
    best = min((k for k in res if k[0] == bestH), key=res.get)

    R = [r for r in rows if r["H"] == bestH]
    # bağımsız dallar
    def perf_only(beta):
        return float(np.mean([rps(T.outcome_probs(T.score_matrix(
            math.exp(r["mu"] + r["home"] + beta * r["dT"]), math.exp(r["mu"] - beta * r["dT"]), r["rho"])), r["o"])
            for r in R]))
    beta_scores = {b: perf_only(b) for b in BETA}
    bbest = min(beta_scores, key=beta_scores.get)

    def h2h_only(k0):
        out = []
        for r in R:
            base = T.outcome_probs(T.score_matrix(math.exp(r["bh"]), math.exp(r["ba"]), r["rho"]))
            out.append(rps((k0 * base + r["wdl"]) / (k0 + r["sw"]), r["o"]))
        return float(np.mean(out))
    k0s = {k: h2h_only(k) for k in (3.0, 6.0, 12.0, 24.0, 48.0, 96.0)}
    k0best = min(k0s, key=k0s.get)

    freq = np.bincount([r["o"] for r in R], minlength=3) / len(R)
    naive = float(np.mean([rps(freq, r["o"]) for r in R]))
    summary = {
        "beta_perf_standalone": bbest, "h2h_standalone_prior": k0best,
        "_rapor": {
            "not": "Örneklem içi seçim (iyimser). Üretim ayarlarını evaluate.py iç içe dış testle belirler.",
            "in_sample_secim": {"half_life_days": bestH, "gamma_perf": best[1], "gamma_h2h": best[2]},
            "n_matches": len(R), "seasons": SEASONS,
            "rps_naive_frequencies": naive,
            "rps_by_half_life": {str(H): res[(H, 0.0, 0.0)] for H in HALF_LIVES},
            "rps_base_model": res[(bestH, 0.0, 0.0)],
            "rps_base_plus_perf": min(res[(bestH, gp, 0.0)] for gp in GP),
            "rps_base_plus_h2h": min(res[(bestH, 0.0, gh)] for gh in GH),
            "rps_final": res[best],
            "rps_perf_standalone": beta_scores[bbest],
            "rps_h2h_standalone": k0s[k0best],
            "grid": {f"gp={gp},gh={gh}": res[(bestH, gp, gh)] for gp, gh in itertools.product(GP, GH)},
        },
    }
    T.update_calibrated(summary, source="backtest.py")
    print(json.dumps({k: v for k, v in summary.items() if k != "_rapor"}, indent=1))
    print(json.dumps({k: v for k, v in summary["_rapor"].items() if k != "grid"}, indent=1))


if __name__ == "__main__":
    main()
