"""Güncel tahmini üretir: kalan maçlar, Monte Carlo sezon simülasyonu, panel verisi.

Kullanım:
  python update_data.py      # (isteğe bağlı) güncel sonuçları indir
  python backtest.py         # (isteğe bağlı, haftada bir yeterli) ağırlıkları yeniden kalibre et
  python run.py              # output/predictions.json + output/panel.html
"""
import json
import math
import os
import datetime as dt

import numpy as np

import tahmin as T

SEASON = 2026


def pick_next(rem):
    """Sıradaki maç: ertelenmiş (tarihi geçmiş, skorsuz) olmayan ilk kalan maç."""
    return next((r for r in rem if not r.get("postponed")), None)


POSTPONE_GRACE = dt.timedelta(days=1)


def is_postponed(match_date, now, grace=POSTPONE_GRACE):
    """Skorsuz maç, tarihinin üstünden `grace` kadar zaman geçtiyse ertelenmiş sayılır
    (bugün oynanıp skoru henüz gelmemiş maçlar ertelenmiş sayılmaz)."""
    return match_date < now - grace


def sample_scores(M, u):
    """Skor matrisinden (satır = ev golü) örnekleme. u: [0,1) düzgün sayılar. -> (ev golleri, dep. golleri)"""
    G = M.shape[0]
    cdf = np.cumsum(M.ravel()); cdf[-1] = 1.0
    k = np.searchsorted(cdf, u, side="right")
    return k // G, k % G


def rank_table(pts, gf, ga, HP, HGD, rnd):
    """Süper Lig sıralaması (TFF; 2026-27 statüsünden teyit edilmeli). Puan eşitliğinde sırayla:
    1) eşit puanlı takımların kendi aralarındaki maçlarda aldıkları puan, 2) bu maçlardaki averaj,
    3) genel averaj, 4) attığı gol, 5) kura (gerçekte ayrı maç oynanır).
    Basitleştirme: üçlü eşitlikte alt grup için yeniden hesap yapılmaz.
    pts, gf, ga, rnd: (N, nT); HP, HGD: (N, nT, nT) i'nin j'ye karşı puanı / averajı. Dönüş: 0-tabanlı sıra (N, nT)."""
    eq = pts[:, :, None] == pts[:, None, :]
    mini_p = (HP * eq).sum(2)
    mini_gd = (HGD * eq).sum(2)
    N, nT = pts.shape
    pos = np.empty((N, nT), int)
    for s in range(N):   # lexsort son anahtar en önemli
        o = np.lexsort((-rnd[s], -gf[s], -(gf[s] - ga[s]), -mini_gd[s], -mini_p[s], -pts[s]))
        pos[s, o] = np.arange(nT)
    return pos


def _cond_rate(hit, cond, grp):
    """P(hit | cond). grp verilirse her parametre çekilişi içinde ayrı hesaplanıp ortalaması alınır;
    böylece "kazandıysa takım aslında güçlüymüş" bilgisi maçın kendi etkisine karışmaz."""
    if not cond.any():
        return np.nan
    if grp is None:
        return float(hit[cond].mean())
    K = grp.max() + 1
    num = np.bincount(grp[cond], hit[cond].astype(float), K)
    den = np.bincount(grp[cond], minlength=K)
    ok = den > 0
    return float((num[ok] / den[ok]).mean())


def match_importance(res, pos, i_h, i_a, nT, eu, rel, grp=None):
    """Bir maçın sonucunun iki takımın hedeflerine etkisi: P(hedef | kazanır), P(hedef | X), P(hedef | kaybeder).
    swing = hedefler arasında en büyük |kazanırsa - kaybederse| farkı. res: 0 ev, 1 X, 2 dep."""
    goals = dict(title=lambda p: p == 0, europe=lambda p: p < eu, releg=lambda p: p >= nT - rel)
    out = {}
    for side, i, win, loss in (("home", i_h, 0, 2), ("away", i_a, 2, 0)):
        d = {}
        for g, f in goals.items():
            hit = f(pos[:, i])
            d[g] = [round(_cond_rate(hit, res == c, grp), 4) for c in (win, 1, loss)]
        out[side] = d
        sw = [abs(v[0] - v[2]) for v in d.values() if not np.isnan(v[0] - v[2])]
        out[side + "_swing"] = round(float(max(sw)) if sw else 0.0, 4)
    out["swing"] = max(out["home_swing"], out["away_swing"])
    return out


def key_matches(preds, imp, t0, days=None, top=10):
    """En önemli kalan maçlar (swing'e göre). days verilirse yalnız önümüzdeki o kadar gün."""
    out = []
    for j, (m, r) in enumerate(preds):
        if is_postponed(m["date"], t0) or (days and m["date"] > t0 + dt.timedelta(days=days)):
            continue
        x = imp[j]
        out.append(dict(home_team=T.disp(m["home"]), away_team=T.disp(m["away"]), date=m["date"].strftime("%Y-%m-%d"),
                        round=m["round"], p=[round(float(v), 4) for v in r["final"]],
                        swing=x["swing"], home=x["home"], away=x["away"]))
    return sorted(out, key=lambda x: -x["swing"])[:top]


def main(out_dir=None, now=None):
    cfg = T.load_config()
    ms = T.load_matches()
    ev = T.load_events()
    t0 = now or dt.datetime.now()
    season = [m for m in ms if m["season"] == SEASON]
    played = [m for m in season if m["hg"] is not None]
    remaining = sorted([m for m in season if m["hg"] is None], key=lambda m: m["date"])
    preseason = not played
    if preseason:   # sezon başı modu: yalnız geçmiş sezonlar + yükselen takım ön kabulü
        if not remaining:
            raise ValueError(f"{SEASON} sezonu için fikstür yok")
        t_fit = min(m["date"] for m in remaining) - dt.timedelta(days=1)
    else:
        t_fit = max(m["date"] for m in played) + dt.timedelta(hours=3)

    P = T.Predictor(ms, t_fit, SEASON, cfg, ev)
    teams = T.season_teams(ms, SEASON)
    ti = {t: i for i, t in enumerate(teams)}
    nT = len(teams)

    # --- mevcut tablo
    pts = np.zeros(nT); gf = np.zeros(nT); ga = np.zeros(nT); n = np.zeros(nT)
    form = {t: [] for t in teams}
    for m in played:
        h, a = ti[m["home"]], ti[m["away"]]
        gf[h] += m["hg"]; ga[h] += m["ag"]; gf[a] += m["ag"]; ga[a] += m["hg"]; n[h] += 1; n[a] += 1
        if m["hg"] > m["ag"]:
            pts[h] += 3; form[m["home"]].append("G"); form[m["away"]].append("M")
        elif m["hg"] < m["ag"]:
            pts[a] += 3; form[m["home"]].append("M"); form[m["away"]].append("G")
        else:
            pts[h] += 1; pts[a] += 1; form[m["home"]].append("B"); form[m["away"]].append("B")
    cur_rank = np.lexsort((-gf, -(gf - ga), -pts))
    cur_pos = np.empty(nT, int); cur_pos[cur_rank] = np.arange(1, nT + 1)

    # --- Monte Carlo ("sıcak" simülasyon: her parametre çekilişi bir sezon grubunu oynatır)
    N = cfg["n_sims"]
    rng = np.random.default_rng(cfg["seed"])
    K = cfg.get("param_draws", 0)
    draws = P.param_draws(K, rng) if K else None
    grp = np.arange(N) % K if K else None
    _cache = {}

    def match(h, a):
        """Maç tahmini. Belirsizlik açıksa skor matrisi K çekilişin ortalamasıdır (bütünleşik tahmin),
        böylece gösterilen olasılıklar simülasyonla tutarlı olur. Dallar (base/perf/h2h) nokta tahminidir."""
        if (h, a) not in _cache:
            r = P.match(h, a)
            if K:
                Ms = [T.score_matrix(*P.lambdas_draw(h, a, d), P.model["rho"]) for d in draws]
                r = dict(r, Ms=Ms, M=np.mean(Ms, axis=0))
                r["final"] = T.outcome_probs(r["M"])
                G = np.arange(T.MAXG + 1)
                r["lh"], r["la"] = float(r["M"].sum(1) @ G), float(r["M"].sum(0) @ G)
            _cache[(h, a)] = r
        return _cache[(h, a)]

    preds = [(m, match(m["home"], m["away"])) for m in remaining]

    S_pts = np.tile(pts, (N, 1)); S_gf = np.tile(gf, (N, 1)); S_ga = np.tile(ga, (N, 1))
    HP = np.zeros((N, nT, nT), np.int16); HGD = np.zeros((N, nT, nT), np.int16)
    for m in played:
        h, a = ti[m["home"]], ti[m["away"]]
        ph = 3 if m["hg"] > m["ag"] else 1 if m["hg"] == m["ag"] else 0
        pa = 3 if m["ag"] > m["hg"] else 1 if m["hg"] == m["ag"] else 0
        HP[:, h, a] += ph; HP[:, a, h] += pa
        HGD[:, h, a] += m["hg"] - m["ag"]; HGD[:, a, h] += m["ag"] - m["hg"]
    RES = np.empty((len(preds), N), np.int8)
    for j, (m, r) in enumerate(preds):
        h, a = ti[m["home"]], ti[m["away"]]
        u = rng.random(N)
        if K:
            hg = np.empty(N, int); ag = np.empty(N, int)
            for k in range(K):
                sel = grp == k
                hg[sel], ag[sel] = sample_scores(r["Ms"][k], u[sel])
        else:
            hg, ag = sample_scores(r["M"], u)
        S_gf[:, h] += hg; S_ga[:, h] += ag; S_gf[:, a] += ag; S_ga[:, a] += hg
        ph = np.where(hg > ag, 3, np.where(hg == ag, 1, 0)); pa = np.where(ag > hg, 3, np.where(hg == ag, 1, 0))
        S_pts[:, h] += ph; S_pts[:, a] += pa
        HP[:, h, a] += ph.astype(np.int16); HP[:, a, h] += pa.astype(np.int16)
        HGD[:, h, a] += (hg - ag).astype(np.int16); HGD[:, a, h] += (ag - hg).astype(np.int16)
        RES[j] = np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
    pos = rank_table(S_pts, S_gf, S_ga, HP, HGD, rng.random((N, nT)))
    pos_dist = np.stack([(pos == p).mean(0) for p in range(nT)], axis=1)  # takım x sıra

    rel = cfg["relegation_spots"]; eu = cfg["europe_spots"]
    imp = {j: match_importance(RES[j], pos, ti[m["home"]], ti[m["away"]], nT, eu, rel, grp)
           for j, (m, r) in enumerate(preds)}
    jix = {id(m): j for j, (m, r) in enumerate(preds)}
    out_teams = []
    for t in teams:
        i = ti[t]
        my = [(m, r) for m, r in preds if t in (m["home"], m["away"])]
        rem = []
        for m, r in my:
            home = m["home"] == t
            pW, pD, pL = (r["final"] if home else r["final"][::-1])
            rem.append(dict(opp=T.disp(m["away"] if home else m["home"]), opp_key=m["away"] if home else m["home"],
                            home=home, date=m["date"].strftime("%Y-%m-%d %H:%M"), round=m["round"],
                            postponed=is_postponed(m["date"], t0),
                            p=[round(float(x), 4) for x in (pW, pD, pL)],
                            xpts=round(float(3 * pW + pD), 3),
                            importance=imp[jix[id(m)]]["home" if home else "away"],
                            swing=imp[jix[id(m)]]["home_swing" if home else "away_swing"]))
        kp = P.perf["kpis"][t]
        out_teams.append(dict(
            key=t, name=T.disp(t), played=int(n[i]), pts=int(pts[i]), gf=int(gf[i]), ga=int(ga[i]),
            pos=int(cur_pos[i]), form="".join(form[t][-5:]),
            exp_pts=round(float(S_pts[:, i].mean()), 2),
            pts_p10=float(np.percentile(S_pts[:, i], 10)), pts_p90=float(np.percentile(S_pts[:, i], 90)),
            xpts_remaining=round(sum(x["xpts"] for x in rem), 2), max_pts_remaining=3 * len(rem),
            exp_pos=round(float((pos[:, i] + 1).mean()), 2),
            p_title=float(pos_dist[i, 0]), p_top2=float(pos_dist[i, :2].sum()),
            p_europe=float(pos_dist[i, :eu].sum()), p_releg=float(pos_dist[i, nT - rel:].sum()),
            pos_dist=[round(float(x), 4) for x in pos_dist[i]],
            topsis=round(float(P.perf["C"][t]), 4), perf_z=round(float(P.perf["T"][t]), 3),
            att=round(float(P.model["att"][t]), 3), defn=round(float(P.model["defn"][t]), 3),
            ctx=[round(x, 4) for x in P.ctx.get(t, [0, 0])],
            kpis={k: round(float(v), 3) for k, v in kp.items()},
            remaining=rem, next=pick_next(rem),
        ))
    out_teams.sort(key=lambda x: (x["pos"]))

    # --- tüm ikili eşleşmeler (A ev sahibi, B deplasman)
    pairs, hist = {}, {}
    for h in teams:
        for a in teams:
            if h == a:
                continue
            r = match(h, a)
            M = r["M"]
            top = np.argsort(-M.ravel())[:5]
            pairs[f"{h}|{a}"] = dict(
                base=[round(float(x), 4) for x in r["base"]], perf=[round(float(x), 4) for x in r["perf"]],
                h2h=[round(float(x), 4) for x in r["h2h"]], h2h_n=r["h2h_n"],
                final=[round(float(x), 4) for x in r["final"]],
                xg=[round(r["lh"], 2), round(r["la"], 2)],
                scores=[[int(k // (T.MAXG + 1)), int(k % (T.MAXG + 1)), round(float(M.ravel()[k]), 4)] for k in top])
            pk = "|".join(sorted((h, a)))
            if pk not in hist:
                past = [m for m in P.h2hix.get(frozenset((h, a)), [])]
                hist[pk] = [dict(d=m["date"].strftime("%Y-%m-%d"), h=T.disp(m["home"]), a=T.disp(m["away"]),
                                 hg=m["hg"], ag=m["ag"]) for m in sorted(past, key=lambda m: m["date"], reverse=True)[:10]]

    cal = {}
    calp = os.path.join(T.ROOT, "config_calibrated.json")
    if os.path.exists(calp):
        with open(calp, encoding="utf-8") as fh:
            cal = json.load(fh).get("_rapor", {})
        cal.pop("grid", None)

    out = dict(
        generated_at=t0.strftime("%Y-%m-%d %H:%M"), season="2026-27", preseason=preseason,
        fit_date=t_fit.strftime("%Y-%m-%d %H:%M"),
        data_through=max(m["date"] for m in (played or [m for m in ms if m["hg"] is not None])).strftime("%Y-%m-%d"),
        param_draws=K, tiebreak="ikili puan > ikili averaj > genel averaj > atılan gol > kura",
        key_matches=key_matches(preds, imp, t0, days=21),
        key_matches_season=key_matches(preds, imp, t0),
        n_played=len(played), n_remaining=len(remaining), n_sims=N, n_teams=nT,
        relegation_spots=rel, europe_spots=eu,
        history_seasons="2019-20 → 2026-27", n_history_matches=sum(1 for m in ms if m["hg"] is not None),
        model=dict(home_adv=round(float(P.model["home"]), 3), rho=round(P.model["rho"], 3),
                   half_life_days=cfg["half_life_days"], gamma_perf=cfg["gamma_perf"], gamma_h2h=cfg["gamma_h2h"],
                   ridge=cfg["ridge"],
                   beta_perf_standalone=cfg["beta_perf_standalone"], h2h_prior=cfg["h2h_standalone_prior"],
                   h2h_half_life_days=cfg["h2h_half_life_days"]),
        ahp=dict(criteria=cfg["ahp"]["criteria"], weights={k: round(float(v), 4) for k, v in P.perf["ahp_w"].items()},
                 cr=round(float(P.perf["ahp_cr"]), 4), pairwise=cfg["ahp"]["pairwise"]),
        backtest=cal,
        events=[{k: v for k, v in e.items() if k != "date_dt"} | {"team_name": T.disp(e["team"])} for e in ev],
        teams=out_teams, pairs=pairs, h2h_history=hist,
        team_names={t: T.disp(t) for t in teams},
    )
    out_dir = out_dir or os.path.join(T.ROOT, "output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "predictions.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, separators=(",", ":"))
    print(f"{len(played)} oynanmış, {len(remaining)} kalan maç, {N} simülasyon")
    print(f"{'Takım':16s} {'P':>3s} {'Bekl.':>6s} {'P10-P90':>9s} {'Şamp%':>6s} {'İlk4%':>6s} {'Düşme%':>7s}")
    for x in sorted(out_teams, key=lambda x: -x["exp_pts"]):
        print(f"{x['name']:16s} {x['pts']:3d} {x['exp_pts']:6.1f} {x['pts_p10']:4.0f}-{x['pts_p90']:<4.0f} "
              f"{100*x['p_title']:6.1f} {100*x['p_europe']:6.1f} {100*x['p_releg']:7.1f}")


if __name__ == "__main__":
    main()
