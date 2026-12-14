"""Süper Lig tahmin motoru.

Dört dal:
  1. Güç modeli   : zaman ağırlıklı Dixon-Coles Poisson (atak/savunma + iç saha). Önceki sezonlar
                    da dahil, yakın maç daha ağır (yarı ömür = half_life_days).
  2. Performans   : bu sezonki KPI'lar + önceki sezonlar -> AHP ile ağırlık -> TOPSIS skoru.
  3. İkili eşleşme: A-B arasındaki geçmiş maçlar (yakın olan ağır), modelin beklentisinden sapma.
  4. Bağlam       : teknik direktör / transfer olayları (data/events.json).
Hepsi beklenen gol (lambda) üzerinde birleşir; skor dağılımından Monte Carlo ile sezon simüle edilir.
"""
import glob
import json
import math
import os
import warnings
import datetime as dt

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

ROOT = os.path.dirname(os.path.abspath(__file__))
MAXG = 10

NAME_MAP = {
    "Gaziantep F.K.": "Gaziantep",
    "Gaziantep Futbol Kulübü": "Gaziantep",
    "Gazisehir Gaziantep": "Gaziantep",
    "Atakas Hatayspor": "Hatayspor",
    "BB Erzurumspor": "Erzurumspor",
}
DISPLAY = {
    "Besiktas": "Beşiktaş", "Istanbul Basaksehir": "Başakşehir", "Kasimpasa": "Kasımpaşa",
    "Gençlerbirligi": "Gençlerbirliği", "Çaykur Rizespor": "Rizespor", "Çorum": "Çorum FK",
    "Gaziantep": "Gaziantep FK", "Fenerbahçe": "Fenerbahçe", "Galatasaray": "Galatasaray",
}


def disp(t):
    return DISPLAY.get(t, t)


# ----------------------------------------------------------------------------- veri
def load_matches():
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "sl_*.json"))):
        season = int(os.path.basename(f)[3:7])
        with open(f, encoding="utf-8") as fh:
            for m in json.load(fh):
                rows.append(dict(
                    season=season, round=m["RoundNumber"],
                    date=dt.datetime.strptime(m["DateUtc"], "%Y-%m-%d %H:%M:%SZ"),
                    home=NAME_MAP.get(m["HomeTeam"], m["HomeTeam"]),
                    away=NAME_MAP.get(m["AwayTeam"], m["AwayTeam"]),
                    hg=m["HomeTeamScore"], ag=m["AwayTeamScore"]))
    rows.sort(key=lambda r: r["date"])
    return rows


def load_config(prefer_calibrated=True):
    with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    cal = os.path.join(ROOT, "config_calibrated.json")
    if prefer_calibrated and os.path.exists(cal):
        with open(cal, encoding="utf-8") as fh:
            cfg.update({k: v for k, v in json.load(fh).items() if not k.startswith("_")})
    return cfg


EVENT_DEFAULTS = {"date": None, "att_delta": 0.0, "def_delta": 0.0, "note": "", "verified": False}
EVENT_TYPES = ("coach", "transfer_in", "transfer_out", "injury", "other")
EVENT_MAX_DELTA = 0.3   # log-gol; ±%35'ten büyük etki büyük olasılıkla yazım hatasıdır


def update_calibrated(fields, source):
    """config_calibrated.json'a alan birleştirir (yazanlar: backtest.py ve evaluate.py, farklı alanlar)."""
    path = os.path.join(ROOT, "config_calibrated.json")
    cur = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    cur.update(fields)
    cur["_aciklama"] = ("Otomatik üretilir. Üretim ayarları (half_life_days, ridge, gamma_perf, gamma_h2h) evaluate.py "
                        "iç içe dış testinden; bağımsız dal ayarları backtest.py'den gelir.")
    cur.setdefault("_kaynak", {})[source] = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cur, fh, ensure_ascii=False, indent=1)


def _parse_date(v):
    return dt.datetime.strptime(v, "%Y-%m-%d")


def _schema_problem(e):
    """Olay kaydında modeli bozacak bir sorun varsa açıklamasını döndürür, yoksa None."""
    if e["type"] not in EVENT_TYPES:
        return f"bilinmeyen type '{e['type']}' (izinli: {', '.join(EVENT_TYPES)})"
    for k in ("att_delta", "def_delta"):
        v = e[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or abs(v) > EVENT_MAX_DELTA:
            return f"{k}={v!r} sayı değil ya da |değer| > {EVENT_MAX_DELTA}"
    if e["type"] == "coach" and (e["att_delta"] or e["def_delta"]):
        return "coach olayında delta 0 olmalı (hoca etkisi eski maçların ağırlığıyla modellenir)"
    if e.get("date_precision", "exact") not in ("exact", "approx"):
        return f"date_precision '{e['date_precision']}' (izinli: exact, approx)"
    return None


def load_events(path=None):
    """Olayları okur ve doğrular.
    - team/type eksikse olay atlanır (uyarı).
    - Diğer eksik alanlar varsayılanla doldurulur (uyarı).
    - Tarih yoksa ya da YYYY-AA-GG değilse olay modele girmez (uyarı)."""
    path = path or os.path.join(ROOT, "data", "events.json")
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)["events"]
    out = []
    for i, e in enumerate(raw):
        tag = f"events.json #{i} ({e.get('team')})"
        if not e.get("team") or not e.get("type"):
            warnings.warn(f"{tag}: 'team' ve 'type' zorunlu, olay atlandı")
            continue
        missing = [k for k in EVENT_DEFAULTS if k not in e]
        for k, v in EVENT_DEFAULTS.items():
            e.setdefault(k, v)
        try:
            e["date_dt"] = _parse_date(e["date"]) if e["date"] else None
        except (TypeError, ValueError):
            warnings.warn(f"{tag}: tarih '{e['date']}' YYYY-AA-GG değil, olay modele girmeyecek")
            e["date"], e["date_dt"] = None, None
            missing = [k for k in missing if k != "date"]
        if missing:
            note = " (tarih yok, olay modele girmeyecek)" if "date" in missing else ""
            warnings.warn(f"{tag}: eksik alan {missing}, varsayılan kullanıldı{note}")
        prob = _schema_problem(e)
        if prob:
            warnings.warn(f"{tag}: {prob}; olay atlandı")
            continue
        if e.get("verified") and not e.get("source"):
            warnings.warn(f"{tag}: verified=true ama source yok")
        if e.get("new_coach_date"):
            try:
                _parse_date(e["new_coach_date"])
            except (TypeError, ValueError):
                warnings.warn(f"{tag}: new_coach_date '{e['new_coach_date']}' YYYY-AA-GG değil")
        out.append(e)
    seen = {}
    for e in out:
        if e["type"] == "coach" and e["date_dt"]:
            key = e["team"]
            for d0 in seen.get(key, []):
                if abs((e["date_dt"] - d0).days) <= 14:
                    warnings.warn(f"events.json ({key}): 14 gün içinde iki coach olayı; aynı değişiklik iki kez girilmiş "
                                  f"olabilir (ayrılış ve geliş tek olaydır)")
            seen.setdefault(key, []).append(e["date_dt"])
    return out


def season_teams(matches, season):
    return sorted({m["home"] for m in matches if m["season"] == season} |
                  {m["away"] for m in matches if m["season"] == season})


# ----------------------------------------------------------------------------- 1) güç modeli
def fit_strength(matches, t0, season, cfg, events=()):
    """Zaman ağırlıklı Poisson + Dixon-Coles rho. t0'dan önceki maçlarla."""
    played = [m for m in matches if m["hg"] is not None and m["date"] < t0]
    if not played:
        raise ValueError(f"{t0:%Y-%m-%d} öncesi oynanmış maç yok; model kurulamaz")
    cur = season_teams(matches, season)
    if not cur:
        raise ValueError(f"{season} sezonu için fikstür/takım listesi yok (data/sl_{season}.json?)")
    prev = set(season_teams(matches, season - 1))
    teams = sorted({m["home"] for m in played} | {m["away"] for m in played} | set(cur))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)

    hi = np.array([idx[m["home"]] for m in played], dtype=int)
    ai = np.array([idx[m["away"]] for m in played], dtype=int)
    hg = np.array([m["hg"] for m in played], float)
    ag = np.array([m["ag"] for m in played], float)
    age = np.array([(t0 - m["date"]).days for m in played], float)
    w = 0.5 ** (age / cfg["half_life_days"])

    # teknik direktör değişikliği: o takımın eski maçlarının ağırlığını düşür
    for e in events:
        if e["type"] == "coach" and e["date_dt"] and e["date_dt"] < t0 and e["team"] in idx:
            ti = idx[e["team"]]
            before = np.array([m["date"] < e["date_dt"] for m in played])
            w = np.where(before & ((hi == ti) | (ai == ti)), w * cfg["coach_prev_factor"], w)

    ca = np.zeros(n)
    cd = np.zeros(n)
    for t in cur:  # bu sezon çıkan takımların ön kabulü
        if t not in prev:
            ca[idx[t]] = cfg["promoted_prior"]["att"]
            cd[idx[t]] = cfg["promoted_prior"]["def"]
    lam = cfg["ridge"]

    def f(x):
        mu, hm, att, de = x[0], x[1], x[2:2 + n], x[2 + n:]
        lh = mu + hm + att[hi] - de[ai]
        la = mu + att[ai] - de[hi]
        Lh, La = np.exp(lh), np.exp(la)
        val = np.sum(w * (Lh - hg * lh)) + np.sum(w * (La - ag * la)) \
            + lam * (np.sum((att - ca) ** 2) + np.sum((de - cd) ** 2))
        gh, ga = w * (Lh - hg), w * (La - ag)
        g = np.empty_like(x)
        g[0] = gh.sum() + ga.sum()
        g[1] = gh.sum()
        g[2:2 + n] = np.bincount(hi, gh, n) + np.bincount(ai, ga, n) + 2 * lam * (att - ca)
        g[2 + n:] = -np.bincount(ai, gh, n) - np.bincount(hi, ga, n) + 2 * lam * (de - cd)
        return val, g

    x0 = np.zeros(2 + 2 * n)
    x0[0] = math.log(max(ag.mean(), 0.3)) if len(ag) else 0.1
    x0[1] = 0.2
    res = minimize(f, x0, jac=True, method="L-BFGS-B")
    x = res.x
    mu, hm, att, de = x[0], x[1], x[2:2 + n], x[2 + n:]

    # Dixon-Coles rho (düşük skorlu maçlarda beraberlik düzeltmesi)
    Lh = np.exp(mu + hm + att[hi] - de[ai])
    La = np.exp(mu + att[ai] - de[hi])
    m00 = (hg == 0) & (ag == 0); m01 = (hg == 0) & (ag == 1)
    m10 = (hg == 1) & (ag == 0); m11 = (hg == 1) & (ag == 1)

    def nll_rho(r):
        tau = np.ones_like(Lh)
        tau[m00] = 1 - Lh[m00] * La[m00] * r
        tau[m01] = 1 + Lh[m01] * r
        tau[m10] = 1 + La[m10] * r
        tau[m11] = 1 - r
        if np.any(tau <= 0):
            return 1e9
        return -np.sum(w * np.log(tau))

    rho = minimize_scalar(nll_rho, bounds=(-0.25, 0.15), method="bounded").x

    # parametre belirsizliği: ağırlıklı Poisson + ridge amacının Hessian'ı (Laplace yaklaşımı)
    Lh = np.exp(mu + hm + att[hi] - de[ai]); La = np.exp(mu + att[ai] - de[hi])
    D = 2 + 2 * n
    Xh = np.zeros((len(hi), D)); Xa = np.zeros((len(hi), D))
    r_ = np.arange(len(hi))
    Xh[:, 0] = 1; Xh[:, 1] = 1; Xh[r_, 2 + hi] = 1; Xh[r_, 2 + n + ai] = -1
    Xa[:, 0] = 1; Xa[r_, 2 + ai] = 1; Xa[r_, 2 + n + hi] = -1
    H = (Xh * (w * Lh)[:, None]).T @ Xh + (Xa * (w * La)[:, None]).T @ Xa
    H[2:, 2:] += 2 * lam * np.eye(2 * n)
    cov = np.linalg.inv(H + 1e-9 * np.eye(D))
    return dict(teams=teams, idx=idx, mu=mu, home=hm, att=dict(zip(teams, att)),
                defn=dict(zip(teams, de)), rho=float(rho), x=x, cov=cov)


def base_log_lambdas(model, h, a):
    return (model["mu"] + model["home"] + model["att"][h] - model["defn"][a],
            model["mu"] + model["att"][a] - model["defn"][h])


def score_matrix(lh, la, rho):
    g = np.arange(MAXG + 1)
    M = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    M[0, 0] *= max(1 - lh * la * rho, 1e-6)
    M[0, 1] *= max(1 + lh * rho, 1e-6)
    M[1, 0] *= max(1 + la * rho, 1e-6)
    M[1, 1] *= max(1 - rho, 1e-6)
    return M / M.sum()


def outcome_probs(M):
    return np.array([np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum()])


# ----------------------------------------------------------------------------- 2) AHP + TOPSIS
def ahp_weights(pairwise):
    A = np.array(pairwise, float)
    vals, vecs = np.linalg.eig(A)
    k = np.argmax(vals.real)
    w = np.abs(vecs[:, k].real)
    w /= w.sum()
    n = len(A)
    ci = (vals[k].real - n) / (n - 1)
    ri = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}[n]
    return w, (ci / ri if ri else 0.0)


def topsis(X, weights, types):
    X = np.asarray(X, float)
    norm = np.sqrt((X ** 2).sum(0))
    norm[norm == 0] = 1
    V = X / norm * weights
    best = np.where(np.array(types) == "benefit", V.max(0), V.min(0))
    worst = np.where(np.array(types) == "benefit", V.min(0), V.max(0))
    d_best = np.sqrt(((V - best) ** 2).sum(1))
    d_worst = np.sqrt(((V - worst) ** 2).sum(1))
    return d_worst / (d_best + d_worst + 1e-12)


def team_kpis(matches, t0, season, model, cfg):
    teams = season_teams(matches, season)
    cur = [m for m in matches if m["season"] == season and m["hg"] is not None and m["date"] < t0]
    st = {t: dict(n=0, pts=0, gf=0, ga=0, an=0, apts=0, res=[]) for t in teams}
    for m in cur:
        for t, gf, ga, home in ((m["home"], m["hg"], m["ag"], True), (m["away"], m["ag"], m["hg"], False)):
            p = 3 if gf > ga else 1 if gf == ga else 0
            s = st[t]
            s["n"] += 1; s["pts"] += p; s["gf"] += gf; s["ga"] += ga; s["res"].append(p)
            if not home:
                s["an"] += 1; s["apts"] += p

    # önceki sezonlar: yakın olan ağır
    prior = {}
    for t in teams:
        num = den = 0.0
        for k in (1, 2, 3):
            ps = [m for m in matches if m["season"] == season - k and m["hg"] is not None]
            if not ps:
                continue
            wk = cfg["prior_season_decay"] ** (k - 1)
            mine = [(m["hg"], m["ag"]) if m["home"] == t else (m["ag"], m["hg"])
                    for m in ps if t in (m["home"], m["away"])]
            ppg = (sum(3 if a > b else 1 if a == b else 0 for a, b in mine) / len(mine)) if mine \
                else cfg["missing_prior_ppg"]
            num += wk * ppg; den += wk
        prior[t] = num / den if den else cfg["missing_prior_ppg"]

    K = cfg["kpi_shrink_games"]
    tot_n = sum(s["n"] for s in st.values()) or 1
    lg_ppg = sum(s["pts"] for s in st.values()) / tot_n if tot_n > 1 else 1.37
    lg_g = sum(s["gf"] for s in st.values()) / tot_n if tot_n > 1 else 1.35
    lg_appg = (sum(s["apts"] for s in st.values()) / max(sum(s["an"] for s in st.values()), 1)) or 1.1

    def shr(x, n, mean):
        return (x + K * mean) / (n + K)  # x = toplam

    rows = {}
    for t in teams:
        s = st[t]
        last = s["res"][-6:]
        rows[t] = dict(
            ppg=shr(s["pts"], s["n"], lg_ppg),
            gd=shr(s["gf"] - s["ga"], s["n"], 0.0),
            gf=shr(s["gf"], s["n"], lg_g),
            ga=shr(s["ga"], s["n"], lg_g),
            form=shr(sum(last), len(last), lg_ppg),
            away=shr(s["apts"], s["an"], lg_appg),
            prior=prior[t],
            rating=model["att"][t] + model["defn"][t],
        )
    return teams, rows, st


def performance_index(matches, t0, season, model, cfg):
    crit = cfg["ahp"]["criteria"]
    w, cr = ahp_weights(cfg["ahp"]["pairwise"])
    teams, rows, st = team_kpis(matches, t0, season, model, cfg)
    X = [[rows[t][c["key"]] for c in crit] for t in teams]
    # TOPSIS vektör normalizasyonu negatif değerlerde bozulur: sütunları pozitife kaydır
    X = np.array(X, float)
    X = X - X.min(0) + 1e-3
    C = topsis(X, w, [c["type"] for c in crit])
    T = (C - C.mean()) / (C.std() + 1e-9)
    return dict(teams=teams, C=dict(zip(teams, C)), T=dict(zip(teams, T)), kpis=rows, stats=st,
                ahp_w=dict(zip([c["key"] for c in crit], w)), ahp_cr=cr)


# ----------------------------------------------------------------------------- 3) ikili eşleşme
def h2h_index(matches):
    ix = {}
    for m in matches:
        if m["hg"] is not None:
            ix.setdefault(frozenset((m["home"], m["away"])), []).append(m)
    return ix


def h2h_branch(h2hix, t0, h, a, model, cfg):
    """Modelin beklentisinden sapma (gol bazlı, büzülmüş) + bağımsız G/B/M dağılımı."""
    past = [m for m in h2hix.get(frozenset((h, a)), []) if m["date"] < t0]
    num_h = num_a = sw = 0.0
    wdl = np.zeros(3)
    for m in past:
        wt = 0.5 ** ((t0 - m["date"]).days / cfg["h2h_half_life_days"])
        if m["home"] in model["att"] and m["away"] in model["att"]:
            elh, ela = (math.exp(v) for v in base_log_lambdas(model, m["home"], m["away"]))
        else:
            elh = ela = 1.3
        gh, ga = (m["hg"], m["ag"])
        if m["home"] == h:
            rh, ra = math.log((gh + .5) / (elh + .5)), math.log((ga + .5) / (ela + .5))
            o = 0 if gh > ga else 1 if gh == ga else 2
        else:
            rh, ra = math.log((ga + .5) / (ela + .5)), math.log((gh + .5) / (elh + .5))
            o = 0 if ga > gh else 1 if ga == gh else 2
        num_h += wt * rh; num_a += wt * ra; sw += wt
        wdl[o] += wt
    k = cfg["h2h_shrink"]
    return dict(R_h=num_h / (sw + k), R_a=num_a / (sw + k), n=len(past), sw=sw, wdl=wdl)


# ----------------------------------------------------------------------------- 4) bağlam
def context_adjust(matches, t0, season, events, cfg):
    adj = {}
    cur = [m for m in matches if m["season"] == season and m["hg"] is not None and m["date"] < t0]
    for e in events:
        if not e["date_dt"] or e["date_dt"] > t0:
            continue
        n_after = sum(1 for m in cur if m["date"] >= e["date_dt"] and e["team"] in (m["home"], m["away"]))
        f = cfg.get("event_delta_scale", 1.0) * cfg["event_k"] / (cfg["event_k"] + n_after)
        a = adj.setdefault(e["team"], [0.0, 0.0])
        a[0] += e.get("att_delta", 0) * f
        a[1] += e.get("def_delta", 0) * f
    return adj


# ----------------------------------------------------------------------------- birleşik tahmin
# ------------------------------------------------------------------ pi-ratings (Constantinou & Fenton 2013)
PI_B, PI_C = 10.0, 3.0


def _pi_expected_gd(r):
    return np.sign(r) * (PI_B ** (np.abs(r) / PI_C) - 1)


def pi_ratings(matches, lam=0.035, gam=0.7):
    """Her takım için ayrı iç saha / deplasman puanı. Maçlar kronolojik işlenir.
    Dönüş: (maç anahtarı -> maç ÖNCESİ beklenen gol farkı, güncel puanlar).
    Lige yeni gelen takım, o anki en düşük 3 takımın ortalamasıyla başlar."""
    R = {}
    pre = {}
    played = sorted((m for m in matches if m["hg"] is not None), key=lambda m: m["date"])

    def init(t):
        if t not in R:
            if len(R) >= 6:
                low = sorted(R.values(), key=lambda x: x[0] + x[1])[:3]
                R[t] = [float(np.mean([x[0] for x in low])), float(np.mean([x[1] for x in low]))]
            else:
                R[t] = [0.0, 0.0]

    for m in played:
        h, a = m["home"], m["away"]
        init(h); init(a)
        g_hat = _pi_expected_gd(R[h][0]) - _pi_expected_gd(R[a][1])
        pre[match_key(m)] = float(g_hat)
        e = (m["hg"] - m["ag"]) - g_hat
        psi = PI_C * math.log10(1 + abs(e)) * np.sign(e)
        old_hh, old_aa = R[h][0], R[a][1]
        R[h][0] += psi * lam
        R[h][1] += (R[h][0] - old_hh) * gam
        R[a][1] -= psi * lam
        R[a][0] += (R[a][1] - old_aa) * gam
    return pre, R


def pi_expected_gd(R, h, a):
    """Oynanmamış maç için beklenen gol farkı (güncel puanlarla)."""
    rh = R.get(h, [0.0, 0.0])[0]
    ra = R.get(a, [0.0, 0.0])[1]
    return float(_pi_expected_gd(rh) - _pi_expected_gd(ra))


def match_key(m):
    return f'{m["date"]:%Y-%m-%d}|{m["home"]}|{m["away"]}'


def fit_ordered_logit(g, o):
    """Sıralı lojistik: P(dep. kazanır) = σ(c1 - a·g), P(dep. ya da X) = σ(c2 - a·g), c1 < c2."""
    g, o = np.asarray(g, float), np.asarray(o, int)

    def nll(x):
        p = ordered_logit_probs(g, x)
        return -np.log(np.clip(p[np.arange(len(o)), o], 1e-12, 1)).sum()

    x = minimize(nll, np.array([0.5, -0.8, 0.3]), method="Nelder-Mead",
                 options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000)).x
    return [float(v) for v in x]


def ordered_logit_probs(g, params):
    a, c1, d = params
    c2 = c1 + abs(d)
    g = np.asarray(g, float)
    sig = lambda z: 1 / (1 + np.exp(-z))
    p_away = sig(c1 - a * g)
    p_away_draw = sig(c2 - a * g)
    P = np.stack([1 - p_away_draw, p_away_draw - p_away, p_away], axis=-1)   # [ev, X, dep]
    return np.clip(P, 1e-9, 1)


class Predictor:
    def __init__(self, matches, t0, season, cfg, events=(), use_context=True):
        self.cfg, self.t0 = cfg, t0
        self.model = fit_strength(matches, t0, season, cfg, events if use_context else ())
        self.perf = performance_index(matches, t0, season, self.model, cfg)
        self.h2hix = h2h_index(matches)
        self.ctx = context_adjust(matches, t0, season, events, cfg) if use_context else {}
        self._h2h = {}

    def h2h(self, h, a):
        key = (h, a)
        if key not in self._h2h:
            self._h2h[key] = h2h_branch(self.h2hix, self.t0, h, a, self.model, self.cfg)
        return self._h2h[key]

    def components(self, h, a, gamma_perf=None, gamma_h2h=None):
        c = self.cfg
        gp = c["gamma_perf"] if gamma_perf is None else gamma_perf
        gh = c["gamma_h2h"] if gamma_h2h is None else gamma_h2h
        bh, ba = base_log_lambdas(self.model, h, a)
        T = self.perf["T"]
        dT = (T.get(h, 0) - T.get(a, 0)) / 2
        hh = self.h2h(h, a)
        ch = self.ctx.get(h, [0, 0]); ca = self.ctx.get(a, [0, 0])
        ctx_h, ctx_a = ch[0] - ca[1], ca[0] - ch[1]
        return dict(bh=bh, ba=ba, dT=dT, Rh=hh["R_h"], Ra=hh["R_a"], ctx_h=ctx_h, ctx_a=ctx_a, h2h=hh)

    def lambdas(self, h, a, gamma_perf=None, gamma_h2h=None):
        c = self.cfg
        gp = c["gamma_perf"] if gamma_perf is None else gamma_perf
        gh = c["gamma_h2h"] if gamma_h2h is None else gamma_h2h
        k = self.components(h, a)
        lh = k["bh"] + gp * k["dT"] + gh * k["Rh"] + k["ctx_h"]
        la = k["ba"] - gp * k["dT"] + gh * k["Ra"] + k["ctx_a"]
        return math.exp(lh), math.exp(la)

    def param_draws(self, K, rng):
        """Laplace yaklaşımıyla K parametre çekilişi: her biri {takım: (att, def)} + mu, home."""
        m = self.model
        X = rng.multivariate_normal(m["x"], m["cov"], size=K, method="cholesky")
        n = len(m["teams"])
        return [dict(mu=x[0], home=x[1], att=dict(zip(m["teams"], x[2:2 + n])), defn=dict(zip(m["teams"], x[2 + n:])))
                for x in X]

    def lambdas_draw(self, h, a, d):
        """Bir parametre çekilişinde beklenen goller. Bağlam ayarı (olaylar) aynen eklenir;
        performans/H2H dalları üretimde kapalı olduğundan yalnız güç modeli + bağlam."""
        k = self.components(h, a)
        dh, da = base_log_lambdas(d, h, a)
        c = self.cfg
        lh = dh + c["gamma_perf"] * k["dT"] + c["gamma_h2h"] * k["Rh"] + k["ctx_h"]
        la = da - c["gamma_perf"] * k["dT"] + c["gamma_h2h"] * k["Ra"] + k["ctx_a"]
        return math.exp(lh), math.exp(la)

    def match(self, h, a):
        """Tüm dallar ayrı ayrı + birleşik."""
        c, m = self.cfg, self.model
        k = self.components(h, a)
        base = outcome_probs(score_matrix(math.exp(k["bh"]), math.exp(k["ba"]), m["rho"]))
        b = c["beta_perf_standalone"]
        perf = outcome_probs(score_matrix(math.exp(m["mu"] + m["home"] + b * k["dT"]),
                                          math.exp(m["mu"] - b * k["dT"]), m["rho"]))
        hh = k["h2h"]
        k0 = c["h2h_standalone_prior"]
        h2h = (k0 * base + hh["wdl"]) / (k0 + hh["sw"])
        lh, la = self.lambdas(h, a)
        M = score_matrix(lh, la, m["rho"])
        final = outcome_probs(M)
        return dict(base=base, perf=perf, h2h=h2h, h2h_n=hh["n"], final=final, lh=lh, la=la, M=M)
