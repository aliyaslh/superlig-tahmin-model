"""Adım 3: dürüst değerlendirme (modeli değiştirmez, yalnızca ölçer).

backtest.py parametreleri tüm sezonlarda seçip aynı sezonlarda ölçüyordu (B1: iyimser).
Burada her test sezonu için parametreler YALNIZCA önceki sezonlardan seçilir
(genişleyen pencere, iç içe değerlendirme). Ölçütler:
  RPS, log-loss, Brier, isabet; hafta-blok bootstrap ile %95 güven aralıkları;
  güvenilirlik tablosu + ECE; beraberlik kalibrasyonu; sıcaklık ölçekleme (T<1 keskin, T>1 yumuşak).
Piyasa (bahis oranı) kıyası yok: kaynak (football-data.co.uk) Türkiye'den erişime kapalı.

Kullanım: python evaluate.py            -> output/evaluation.json
"""
import datetime as dt
import itertools
import json
import math
import os

import numpy as np

import tahmin as T
from backtest import rps

SEASONS = [2021, 2022, 2023, 2024, 2025, 2026]   # tahmin edilen sezonlar
TEST_SEASONS = [2023, 2024, 2025, 2026]          # her biri yalnızca öncekilerle ayarlanır
HALF_LIVES = [120, 180, 240]
RIDGES = [1.0, 2.0, 3.0, 5.0]
ENS_W = [1.0, 0.8, 0.65, 0.5, 0.35]   # güç modelinin topluluktaki ağırlığı
GP = [0.0, 0.05, 0.10, 0.20]
GH = [0.0, 0.15, 0.30]
TEMPS = [0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2]   # <1 keskinleştirir, >1 yumuşatır
EPS = 1e-12


# ------------------------------------------------------------------ satırlar
def collect_rows(ms, base_cfg, seasons=SEASONS, half_lives=HALF_LIVES, ridges=RIDGES, today=None):
    """Her (yarı ömür, ridge, maç) için ileriye bakmayan bileşenler. Model yalnızca o haftadan önceki veriyle kurulur.
    pi: o maçtan ÖNCEKİ pi-rating beklenen gol farkı."""
    today = today or dt.datetime.now()
    pi_pre, _ = T.pi_ratings(ms)
    rows = []
    for H, L in itertools.product(half_lives, ridges):
        cfg = dict(base_cfg, half_life_days=H, ridge=L)
        for s in seasons:
            sm = [m for m in ms if m["season"] == s and m["hg"] is not None and m["date"] < today]
            weeks = sorted({(m["date"] - dt.timedelta(days=m["date"].weekday())).date() for m in sm})
            for wk in weeks:
                t0 = dt.datetime.combine(wk, dt.time())
                tgt = [m for m in sm if t0 <= m["date"] < t0 + dt.timedelta(days=7)]
                P = T.Predictor(ms, t0, s, cfg, events=(), use_context=False)
                for m in tgt:
                    k = P.components(m["home"], m["away"])
                    rows.append(dict(H=H, L=L, s=s, wk=str(wk), o=outcome(m["hg"], m["ag"]), rho=P.model["rho"],
                                     pi=pi_pre[T.match_key(m)],
                                     **{x: float(k[x]) for x in ("bh", "ba", "dT", "Rh", "Ra")}))
    return rows


def outcome(hg, ag):
    return 0 if hg > ag else 1 if hg == ag else 2


def probs(r, gp=0.0, gh=0.0, temp=1.0):
    lh = math.exp(r["bh"] + gp * r["dT"] + gh * r["Rh"])
    la = math.exp(r["ba"] - gp * r["dT"] + gh * r["Ra"])
    return temper(np.asarray(T.outcome_probs(T.score_matrix(lh, la, r["rho"]))), temp)


def temper(p, temp):
    """Sıcaklık ölçekleme: p_i ∝ p_i^(1/T). T > 1 olasılıkları yumuşatır (aşırı özgüveni azaltır)."""
    q = np.power(np.clip(p, EPS, 1), 1.0 / temp)
    return q / q.sum(axis=-1, keepdims=True)


# ------------------------------------------------------------------ ölçütler
def metrics(P, o):
    P, o = np.asarray(P, float), np.asarray(o, int)
    Y = np.eye(3)[o]
    c, e = np.cumsum(P, 1)[:, :2], np.cumsum(Y, 1)[:, :2]
    return dict(n=len(o),
                rps=float(((c - e) ** 2).sum(1).mean() / 2),
                logloss=float(-np.log(np.clip(P[np.arange(len(o)), o], EPS, 1)).mean()),
                brier=float(((P - Y) ** 2).sum(1).mean()),
                accuracy=float((P.argmax(1) == o).mean()))


def reliability(P, o, bins=10):
    """Üç sonucun tüm olasılıkları tek havuzda: her kutuda ortalama tahmin vs gerçekleşen oran. ECE = ağırlıklı fark."""
    P, Y = np.asarray(P, float).ravel(), np.eye(3)[np.asarray(o, int)].ravel()
    idx = np.minimum((P * bins).astype(int), bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        pm, ym = float(P[m].mean()), float(Y[m].mean())
        table.append(dict(bin=f"{b / bins:.1f}-{(b + 1) / bins:.1f}", n=int(m.sum()), pred=pm, obs=ym))
        ece += m.sum() / len(P) * abs(pm - ym)
    return table, float(ece)


def draw_calibration(P, o, edges=(0, 0.22, 0.25, 0.28, 0.31, 1.0)):
    pd_, yd = np.asarray(P, float)[:, 1], (np.asarray(o) == 1).astype(float)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (pd_ >= a) & (pd_ < b)
        if m.any():
            out.append(dict(range=f"{a:.2f}-{b:.2f}", n=int(m.sum()), pred=float(pd_[m].mean()), obs=float(yd[m].mean())))
    return dict(mean_pred=float(pd_.mean()), observed=float(yd.mean()), by_bin=out)


def block_bootstrap_diff(loss_a, loss_b, groups, n_boot=2000, seed=0):
    """Ortalama(loss_a - loss_b) için hafta-blok bootstrap %95 GA. Negatif = a daha iyi."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    g = np.asarray(groups)
    keys = np.unique(g)
    sums = np.array([d[g == k].sum() for k in keys])
    cnts = np.array([(g == k).sum() for k in keys])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boot = sums[pick].sum(1) / cnts[pick].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(mean=float(d.mean()), ci95=[float(lo), float(hi)], significant=bool(hi < 0 or lo > 0))


def rps_each(P, o):
    P = np.asarray(P, float)
    Y = np.eye(3)[np.asarray(o, int)]
    return ((np.cumsum(P, 1)[:, :2] - np.cumsum(Y, 1)[:, :2]) ** 2).sum(1) / 2


# ------------------------------------------------------------------ iç içe seçim
def select(rows_train):
    """Sırayla, hepsi eğitim RPS'iyle: (yarı ömür, ridge) yalnız güç modeliyle; gp/gh; sıcaklık;
    pi-rating sıralı lojistik parametreleri; topluluk ağırlığı."""
    by = {}
    for r in rows_train:
        by.setdefault((r["H"], r.get("L", 3.0)), []).append(r)
    H, L = min(by, key=lambda k: np.mean([rps(probs(r), r["o"]) for r in by[k]]))
    R = by[(H, L)]
    gp, gh = min(itertools.product(GP, GH), key=lambda g: np.mean([rps(probs(r, *g), r["o"]) for r in R]))
    temp = min(TEMPS, key=lambda t: np.mean([rps(probs(r, gp, gh, t), r["o"]) for r in R]))
    pi_par = T.fit_ordered_logit([r["pi"] for r in R], [r["o"] for r in R])
    Pb = np.array([probs(r) for r in R])
    Pp = T.ordered_logit_probs([r["pi"] for r in R], pi_par)
    o = [r["o"] for r in R]
    w = min(ENS_W, key=lambda w: metrics(w * Pb + (1 - w) * Pp, o)["rps"])
    return dict(H=H, L=L, gp=gp, gh=gh, temp=temp, pi=pi_par, w=w)


def evaluate(rows, test_seasons=TEST_SEASONS, n_boot=2000):
    ms_all = {}
    out_rows = []
    choices = {}
    for s in test_seasons:
        train = [r for r in rows if r["s"] < s]
        ch = select(train)
        choices[str(s)] = ch
        test = [r for r in rows if r["s"] == s and r["H"] == ch["H"] and r.get("L", 3.0) == ch["L"]]
        freq = np.bincount([r["o"] for r in train if r["H"] == ch["H"] and r.get("L", 3.0) == ch["L"]], minlength=3)
        freq = freq / freq.sum()
        Ppi = T.ordered_logit_probs([r["pi"] for r in test], ch["pi"]) if test else []
        for i, r in enumerate(test):
            pb = probs(r)
            out_rows.append(dict(s=s, wk=r["wk"], o=r["o"],
                                 pi=Ppi[i].tolist(),
                                 ensemble=(ch["w"] * pb + (1 - ch["w"]) * Ppi[i]).tolist(),
                                 naive=freq.tolist(),
                                 base=probs(r).tolist(),
                                 combined=probs(r, ch["gp"], ch["gh"]).tolist(),
                                 combined_t=probs(r, ch["gp"], ch["gh"], ch["temp"]).tolist()))
    o = np.array([r["o"] for r in out_rows])
    g = np.array([f'{r["s"]}-{r["wk"]}' for r in out_rows])
    models = ["naive", "base", "combined", "combined_t", "pi", "ensemble"]
    P = {k: np.array([r[k] for r in out_rows]) for k in models}
    res = dict(n=len(o), choices=choices,
               metrics={k: metrics(P[k], o) for k in models},
               by_season={str(s): {k: metrics(P[k][np.array([r["s"] == s for r in out_rows])],
                                               o[np.array([r["s"] == s for r in out_rows])]) for k in models}
                          for s in test_seasons},
               ece={k: reliability(P[k], o)[1] for k in models},
               reliability={k: reliability(P[k], o)[0] for k in ("base", "combined_t", "ensemble")},
               draws={k: draw_calibration(P[k], o) for k in ("base", "combined", "combined_t")})
    L = {k: rps_each(P[k], o) for k in models}
    res["diff_rps"] = {
        "base_vs_naive": block_bootstrap_diff(L["base"], L["naive"], g, n_boot),
        "combined_vs_base": block_bootstrap_diff(L["combined"], L["base"], g, n_boot),
        "combined_t_vs_combined": block_bootstrap_diff(L["combined_t"], L["combined"], g, n_boot),
        "pi_vs_base": block_bootstrap_diff(L["pi"], L["base"], g, n_boot),
        "ensemble_vs_base": block_bootstrap_diff(L["ensemble"], L["base"], g, n_boot),
    }
    return res


def evaluate_uncertainty(ms, base_cfg, H, L, test_seasons=TEST_SEASONS, K=60, n_boot=2000, today=None, seed=0):
    """Laplace parametre belirsizliği: K çekilişin ortalama olasılığı (bütünleşik) ile tek nokta tahmini karşılaştırılır.
    Ön kayıtlı kural: log-loss'u anlamlı kötüleştirmiyorsa sezon simülasyonunda açılır."""
    today = today or dt.datetime.now()
    rng = np.random.default_rng(seed)
    cfg = dict(base_cfg, half_life_days=H, ridge=L, gamma_perf=0.0, gamma_h2h=0.0)
    out = dict(plug=[], integ=[], o=[], g=[])
    for s in test_seasons:
        sm = [m for m in ms if m["season"] == s and m["hg"] is not None and m["date"] < today]
        for wk in sorted({(m["date"] - dt.timedelta(days=m["date"].weekday())).date() for m in sm}):
            t0 = dt.datetime.combine(wk, dt.time())
            tgt = [m for m in sm if t0 <= m["date"] < t0 + dt.timedelta(days=7)]
            P = T.Predictor(ms, t0, s, cfg, events=(), use_context=False)
            D = P.param_draws(K, rng)
            for m in tgt:
                bh, ba = T.base_log_lambdas(P.model, m["home"], m["away"])
                pl = T.outcome_probs(T.score_matrix(math.exp(bh), math.exp(ba), P.model["rho"]))
                ig = np.mean([T.outcome_probs(T.score_matrix(*map(math.exp, T.base_log_lambdas(d, m["home"], m["away"])),
                                                              P.model["rho"])) for d in D], axis=0)
                out["plug"].append(pl); out["integ"].append(ig)
                out["o"].append(outcome(m["hg"], m["ag"])); out["g"].append(f"{s}-{wk}")
    P1, P2, o = np.array(out["plug"]), np.array(out["integ"]), np.array(out["o"])
    ll = lambda P: -np.log(np.clip(P[np.arange(len(o)), o], 1e-12, 1))
    diff_ll = block_bootstrap_diff(ll(P2), ll(P1), out["g"], n_boot)
    diff_rps = block_bootstrap_diff(rps_each(P2, o), rps_each(P1, o), out["g"], n_boot)
    return dict(n=len(o), plug=metrics(P1, o), integrated=metrics(P2, o),
                ece_plug=reliability(P1, o)[1], ece_integrated=reliability(P2, o)[1],
                diff_logloss=diff_ll, diff_rps=diff_rps,
                enable=not (diff_ll["significant"] and diff_ll["mean"] > 0))


COACH_FACTORS = [1.0, 0.8, 0.6, 0.4, 0.2]


def dedupe_coach_events(events, days=14):
    """Aynı takımda `days` gün içindeki ardışık hoca olaylarını tek olay sayar (geçici + kalıcı hoca gibi)."""
    out = []
    for e in sorted(events, key=lambda e: (e["team"], e["date_dt"])):
        if out and out[-1]["team"] == e["team"] and (e["date_dt"] - out[-1]["date_dt"]).days < days:
            continue
        out.append(e)
    return sorted(out, key=lambda e: e["date_dt"])


def collect_coach_rows(ms, base_cfg, events, factors=COACH_FACTORS, seasons=SEASONS, today=None):
    """Her hoca ağırlığı (coach_prev_factor) için ileriye bakmayan maç tahminleri.
    1.0 = hoca değişikliği yok sayılır. Yalnızca o haftadan önce olmuş olaylar kullanılır (Predictor kuralı)."""
    today = today or dt.datetime.now()
    rows = []
    for f in factors:
        cfg = dict(base_cfg, coach_prev_factor=f, gamma_perf=0.0, gamma_h2h=0.0)
        for s in seasons:
            sm = [m for m in ms if m["season"] == s and m["hg"] is not None and m["date"] < today]
            for wk in sorted({(m["date"] - dt.timedelta(days=m["date"].weekday())).date() for m in sm}):
                t0 = dt.datetime.combine(wk, dt.time())
                tgt = [m for m in sm if t0 <= m["date"] < t0 + dt.timedelta(days=7)]
                P = T.Predictor(ms, t0, s, cfg, events=events, use_context=True)
                for m in tgt:
                    lh, la = P.lambdas(m["home"], m["away"])
                    p = T.outcome_probs(T.score_matrix(lh, la, P.model["rho"]))
                    # değişiklikten sonraki ilk 10 maç içinde mi? (etkinin yoğun olduğu alt küme)
                    recent = any(e["team"] in (m["home"], m["away"]) and e["date_dt"] < m["date"]
                                 and sum(1 for x in sm if e["date_dt"] <= x["date"] < m["date"]
                                         and e["team"] in (x["home"], x["away"])) < 10 for e in events)
                    rows.append(dict(f=f, s=s, wk=str(wk), o=outcome(m["hg"], m["ag"]), p=p.tolist(), recent=recent))
    return rows


def evaluate_coach(rows, test_seasons=TEST_SEASONS, n_boot=2000):
    """İç içe: her test sezonu için katsayı yalnız önceki sezonlarla (RPS) seçilir; 'kapalı' (1.0) ile karşılaştırılır."""
    by = lambda f, ss: [r for r in rows if r["f"] == f and r["s"] in ss]
    chosen, sel, off = {}, [], []
    for s in test_seasons:
        train = [x for x in SEASONS if x < s]
        f = min(COACH_FACTORS, key=lambda f: np.mean([rps(np.array(r["p"]), r["o"]) for r in by(f, train)]))
        chosen[s] = f
        sel += by(f, [s]); off += by(1.0, [s])
    o = np.array([r["o"] for r in off]); g = [f'{r["s"]}-{r["wk"]}' for r in off]
    Ps, Po = np.array([r["p"] for r in sel]), np.array([r["p"] for r in off])
    rec = np.array([r["recent"] for r in off])
    ll = lambda P: -np.log(np.clip(P[np.arange(len(o)), o], 1e-12, 1))
    out = dict(n=len(o), n_recent=int(rec.sum()), chosen=chosen,
               off=metrics(Po, o), selected=metrics(Ps, o),
               diff_rps=block_bootstrap_diff(rps_each(Ps, o), rps_each(Po, o), g, n_boot),
               diff_logloss=block_bootstrap_diff(ll(Ps), ll(Po), g, n_boot),
               diff_rps_recent=block_bootstrap_diff(rps_each(Ps[rec], o[rec]), rps_each(Po[rec], o[rec]),
                                                    [x for x, r in zip(g, rec) if r], n_boot),
               per_factor={f: float(np.mean([rps(np.array(r["p"]), r["o"]) for r in by(f, test_seasons)]))
                           for f in COACH_FACTORS})
    return out


def production_choice(rows, res):
    """Üretim ayarları: (yarı ömür, ridge) tüm sezonlarla iç içe kurala göre seçilir. Bir dal ancak dış testte
    güç modeline göre ANLAMLI kazanç verdiyse açılır; aksi halde ağırlığı 0 (sadelik kuralı)."""
    ch = select(rows)
    d = res["diff_rps"]
    use_comb = d["combined_vs_base"]["significant"] and d["combined_vs_base"]["mean"] < 0
    return {
        "half_life_days": ch["H"], "ridge": ch["L"],
        "gamma_perf": ch["gp"] if use_comb else 0.0,
        "gamma_h2h": ch["gh"] if use_comb else 0.0,
        "_karar": {
            "performans_h2h_dallari": "açık" if use_comb else "kapalı: dış testte anlamlı kazanç yok",
            "pi_rating_toplulugu": "aday (anlamlı değil, tahmin hattında yok)",
            "sicaklik": "uygulanmıyor (anlamlı değil)",
            "secim_disi_aday": {"gp": ch["gp"], "gh": ch["gh"], "temp": ch["temp"], "w_ensemble": ch["w"]},
        },
    }


def main(cache=True):
    os.makedirs(os.path.join(T.ROOT, "output"), exist_ok=True)
    path = os.path.join(T.ROOT, "output", "eval_rows.json")
    ms = T.load_matches()
    if cache and os.path.exists(path):
        rows = json.load(open(path, encoding="utf-8"))
    else:
        rows = collect_rows(ms, T.load_config(prefer_calibrated=False))
        json.dump(rows, open(path, "w", encoding="utf-8"))
    res = evaluate(rows)
    res["generated_at"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    res["note"] = "Piyasa kıyası yok: football-data.co.uk Türkiye'den erişime kapalı."
    res["production"] = production_choice(rows, res)
    T.update_calibrated(res["production"], source="evaluate.py")
    with open(os.path.join(T.ROOT, "output", "evaluation.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    m = res["metrics"]
    print("Dış test maçı:", res["n"], " seçimler:", res["choices"])
    for k in m:
        print(f"{k:11s} RPS {m[k]['rps']:.5f}  logloss {m[k]['logloss']:.4f}  Brier {m[k]['brier']:.4f}  "
              f"isabet {m[k]['accuracy']:.3f}  ECE {res['ece'][k]:.4f}")
    for k, v in res["diff_rps"].items():
        print(f"{k:24s} ΔRPS {v['mean']:+.5f}  GA95 [{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}]  anlamlı={v['significant']}")
    for k, v in res["draws"].items():
        print(f"beraberlik {k:11s} tahmin {v['mean_pred']:.3f}  gerçek {v['observed']:.3f}")
    return res


if __name__ == "__main__":
    import sys
    main(cache="--fresh" not in sys.argv)
