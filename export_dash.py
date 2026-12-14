"""output/predictions.json -> panel için satır tabanlı JSON dosyaları (output/dash/*.json).
Her dosya {rows, meta}; meta, sayıları üreten kodu içerir. Yüzdeler 0-100 ölçeğinde, ekranda
gösterildiği hassasiyette yuvarlanmıştır.
Kullanım: python export_dash.py   (run.py'den sonra)
"""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "output", "dash")


def _away_imp(d, home_key, away_key):
    for t in d["teams"]:
        if t["key"] == away_key:
            for r in t["remaining"]:
                if r["opp_key"] == home_key and not r["home"]:
                    return r.get("importance")
    return None


def _swing(imp):
    return max((abs(v[0] - v[2]) for v in (imp or {}).values()), default=0.0)


def _stake(home, imp_h, away, imp_a):
    """'X için düşme: %19 → %35' gibi kısa açıklama (en büyük etkiye sahip takım ve hedef)."""
    best = None
    for team, imp in ((home, imp_h), (away, imp_a)):
        for g, v in (imp or {}).items():
            if best is None or abs(v[0] - v[2]) > best[0]:
                best = (abs(v[0] - v[2]), team, g, v)
    if not best or best[0] < 0.02:
        return ""
    name = dict(title="şampiyonluk", europe="ilk 4", releg="düşme")[best[2]]
    v = best[3]
    return f"{best[1]} için {name}: kazanırsa %{100 * v[0]:.0f}, kaybederse %{100 * v[2]:.0f}"


def code(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as fh:
        return fh.read()


def pct(x):
    return round(100 * float(x), 1)


EVENT_TYPES = {"coach": "Teknik direktör", "transfer_in": "Transfer (gelen)",
               "transfer_out": "Transfer (giden)", "injury": "Sakatlık", "other": "Diğer"}


def event_rows(events):
    """Olayları panel satırına çevirir; eksik alanlarda çökmez."""
    return [dict(team=e.get("team_name") or e.get("team"), type=EVENT_TYPES.get(e.get("type"), e.get("type")),
                 date=e.get("date"), att_delta=e.get("att_delta", 0), def_delta=e.get("def_delta", 0),
                 note=(f"→ {e['new_coach']} ({e.get('new_coach_date') or '?'}). " if e.get("new_coach") else "") + e.get("note", ""),
                 verified="Evet" if e.get("verified") else "Hayır", source=e.get("source", "")) for e in events]


def main():
    with open(os.path.join(ROOT, "output", "predictions.json"), encoding="utf-8") as fh:
        d = json.load(fh)
    os.makedirs(OUT, exist_ok=True)
    names = d["team_names"]
    info = [{"label": "Veri", "value": f"fixturedownload.com Süper Lig {d['history_seasons']}, "
                                      f"{d['n_history_matches']} oynanmış maç; son maç {d['data_through']}"},
            {"label": "Üretildi", "value": d["generated_at"]}]
    full_code = [{"label": "tahmin.py", "value": code("tahmin.py"), "type": "code", "lang": "python"},
                 {"label": "run.py", "value": code("run.py"), "type": "code", "lang": "python"},
                 {"label": "export_dash.py", "value": code("export_dash.py"), "type": "code", "lang": "python"}]

    def write(name, rows, extra_meta=(), with_code=True):
        meta = list(extra_meta) + info + (full_code if with_code else [])
        with open(os.path.join(OUT, f"{name}.json"), "w", encoding="utf-8") as fh:
            json.dump({"rows": rows, "meta": meta}, fh, ensure_ascii=False, separators=(",", ":"))
        print(name, len(rows))

    # 1) puan tablosu + sezon sonu tahmini
    st = []
    for t in d["teams"]:
        nx = t["next"] or {}
        st.append(dict(
            team=t["name"], key=t["key"], pos=t["pos"], played=t["played"], pts=t["pts"], gf=t["gf"], ga=t["ga"],
            gd=t["gf"] - t["ga"], form=t["form"],
            exp_pts=round(t["exp_pts"], 1), pts_p10=int(t["pts_p10"]), pts_p90=int(t["pts_p90"]),
            xpts_remaining=round(t["xpts_remaining"], 1), max_pts_remaining=t["max_pts_remaining"],
            exp_pos=round(t["exp_pos"], 1),
            p_title=pct(t["p_title"]), p_top2=pct(t["p_top2"]), p_europe=pct(t["p_europe"]), p_releg=pct(t["p_releg"]),
            topsis=round(t["topsis"], 3), perf_z=round(t["perf_z"], 2), att=round(t["att"], 2), defn=round(t["defn"], 2),
            ctx_att=round(t["ctx"][0], 3), ctx_def=round(t["ctx"][1], 3),
            **{f"kpi_{k}": round(v, 2) for k, v in t["kpis"].items()},
            next_opp=nx.get("opp"), next_home=nx.get("home"), next_date=nx.get("date"),
            next_w=pct(nx["p"][0]) if nx else None, next_d=pct(nx["p"][1]) if nx else None,
            next_l=pct(nx["p"][2]) if nx else None,
        ))
    write("standings", st, [{"label": "Simülasyon", "value": f"{d['n_sims']} sezon, {d['n_remaining']} kalan maç"}])

    # 2) sıra dağılımı
    pos = [dict(team=t["name"], pos=i + 1, p=pct(p)) for t in d["teams"] for i, p in enumerate(t["pos_dist"])]
    write("positions", pos, with_code=False)

    # 3) kalan fikstür
    fx = []
    seen = set()
    for t in d["teams"]:
        for r in t["remaining"]:
            if not r["home"]:
                continue
            k = (t["key"], r["opp_key"])
            if k in seen:
                continue
            seen.add(k)
            pr = d["pairs"][f"{t['key']}|{r['opp_key']}"]
            fx.append(dict(id=f"{t['name']} - {r['opp']}", date=r["date"], round=r["round"], home=t["name"], away=r["opp"],
                           p_h=pct(pr["final"][0]), p_d=pct(pr["final"][1]), p_a=pct(pr["final"][2]),
                           xg_h=pr["xg"][0], xg_a=pr["xg"][1],
                           xpts_h=round(3 * pr["final"][0] + pr["final"][1], 2),
                           xpts_a=round(3 * pr["final"][2] + pr["final"][1], 2),
                           top_score=f"{pr['scores'][0][0]}-{pr['scores'][0][1]}",
                           swing=pct(max(r.get("swing", 0), _swing(_away_imp(d, t["key"], r["opp_key"])))),
                           stake=_stake(t["name"], r.get("importance"), r["opp"], _away_imp(d, t["key"], r["opp_key"]))))
    fx.sort(key=lambda r: (r["date"], r["home"]))
    write("fixtures", fx)

    # 3b) kritik maçlar: sonucu hedefleri en çok değiştirenler
    GOAL = dict(title="şampiyonluk", europe="ilk 4", releg="düşme")
    km = []
    for scope, lst in (("Önümüzdeki 3 hafta", d.get("key_matches", [])), ("Sezonun geri kalanı", d.get("key_matches_season", []))):
        for x in lst:
            for side, team in (("home", x["home_team"]), ("away", x["away_team"])):
                g = max(x[side], key=lambda k: abs(x[side][k][0] - x[side][k][2]))
                w, dr, l = x[side][g]
                km.append(dict(id=f"{scope}|{x['home_team']}-{x['away_team']}|{team}", scope=scope, date=x["date"],
                               round=x["round"], match=f"{x['home_team']} - {x['away_team']}", team=team, goal=GOAL[g],
                               p_if_win=pct(w), p_if_draw=pct(dr), p_if_loss=pct(l), swing=pct(abs(w - l)),
                               match_swing=pct(x["swing"])))
    write("keymatches", km, [{"label": "Önem nasıl ölçülür",
                              "value": "Simülasyonlarda bu maçı kazanan ve kaybeden takımın hedefe ulaşma olasılığı karşılaştırılır. "
                                       "Her parametre çekilişi içinde ayrı hesaplanıp ortalaması alınır."}], with_code=False)

    # 4) tüm eşleşmeler, dallar ayrı
    mu = []
    for key, pr in d["pairs"].items():
        h, a = key.split("|")
        mu.append(dict(id=f"{names[h]} - {names[a]}", home=names[h], away=names[a],
                       final_h=pct(pr["final"][0]), final_d=pct(pr["final"][1]), final_a=pct(pr["final"][2]),
                       base_h=pct(pr["base"][0]), base_d=pct(pr["base"][1]), base_a=pct(pr["base"][2]),
                       perf_h=pct(pr["perf"][0]), perf_d=pct(pr["perf"][1]), perf_a=pct(pr["perf"][2]),
                       h2h_h=pct(pr["h2h"][0]), h2h_d=pct(pr["h2h"][1]), h2h_a=pct(pr["h2h"][2]), h2h_n=pr["h2h_n"],
                       xg_h=pr["xg"][0], xg_a=pr["xg"][1],
                       scores=" · ".join(f"{s[0]}-{s[1]} (%{round(100*s[2])})" for s in pr["scores"][:4])))
    write("matchups", mu)

    # 5) ikili geçmiş
    hh = []
    for key, lst in d["h2h_history"].items():
        a, b = key.split("|")
        for m in lst:
            hh.append(dict(pair=f"{names[a]}|{names[b]}", date=m["d"], home=m["h"], away=m["a"],
                           score=f"{m['hg']}-{m['ag']}"))
    write("h2h", hh, with_code=False)

    # 6) AHP
    ah = [dict(key=c["key"], criterion=c["label"], kind="Fayda" if c["type"] == "benefit" else "Maliyet",
               weight=pct(d["ahp"]["weights"][c["key"]])) for c in d["ahp"]["criteria"]]
    write("ahp", ah, [{"label": "Tutarlılık oranı (CR)", "value": str(d["ahp"]["cr"])},
                      {"label": "İkili karşılaştırma matrisi", "value": json.dumps(d["ahp"]["pairwise"]),
                       "type": "code", "lang": "json"}], with_code=False)

    # 7) geriye dönük test: dürüst dış test (evaluate.py) varsa onu göster
    with open(os.path.join(ROOT, "config_calibrated.json"), encoding="utf-8") as fh:
        calib = fh.read()
    ev_path = os.path.join(ROOT, "output", "evaluation.json")
    if os.path.exists(ev_path):
        with open(ev_path, encoding="utf-8") as fh:
            E = json.load(fh)
        lab = [("naive", "Lig ortalaması (G/B/M sıklığı)"),
               ("base", "Güç modeli (Dixon-Coles), kullanılan"),
               ("combined", "Güç + performans + ikili eşleşme"),
               ("pi", "Pi-rating (tek başına)"),
               ("ensemble", "Güç + pi-rating topluluğu")]
        bt = [dict(model=l, rps=round(E["metrics"][k]["rps"], 4), logloss=round(E["metrics"][k]["logloss"], 4),
                   accuracy=pct(E["metrics"][k]["accuracy"]), ece=round(E["ece"][k], 4))
              for k, l in lab if k in E["metrics"]]
        diffs = "; ".join(f'{k}: {v["mean"]:+.4f} [{v["ci95"][0]:+.4f}, {v["ci95"][1]:+.4f}]'
                          for k, v in E["diff_rps"].items())
        write("backtest", bt, [{"label": "Yöntem", "value": "İç içe dış test: her sezon yalnızca önceki sezonlarla ayarlandı"},
                               {"label": "Dış test maçı", "value": str(E["n"])},
                               {"label": "RPS farkları, %95 GA (hafta-blok bootstrap)", "value": diffs},
                               {"label": "Not", "value": E.get("note", "")},
                               {"label": "config_calibrated.json", "value": calib, "type": "code", "lang": "json"},
                               {"label": "evaluate.py", "value": code("evaluate.py"), "type": "code", "lang": "python"}],
              with_code=False)
    else:
        b = d["backtest"]
        bt = [dict(model="Güç modeli (Poisson)", rps=round(b["rps_base_model"], 4))] if "rps_base_model" in b else []
        write("backtest", bt, [{"label": "config_calibrated.json", "value": calib, "type": "code", "lang": "json"}],
              with_code=False)

    # 8) olaylar
    ev = event_rows(d["events"])
    write("events", ev, [{"label": "data/events.json", "value": code("data/events.json"), "type": "code", "lang": "json"}],
          with_code=False)

    # 9) model özeti (tek satır)
    m = d["model"]
    write("model", [dict(season=d["season"], data_through=d["data_through"], generated_at=d["generated_at"],
                         n_played=d["n_played"], n_remaining=d["n_remaining"], n_sims=d["n_sims"],
                         n_history=d["n_history_matches"], home_adv_pct=round(100 * (2.718281828 ** m["home_adv"] - 1)),
                         half_life_days=m["half_life_days"], gamma_perf=m["gamma_perf"], gamma_h2h=m["gamma_h2h"],
                         ahp_cr=d["ahp"]["cr"], relegation_spots=d["relegation_spots"], europe_spots=d["europe_spots"],
                         ridge=m.get("ridge"), param_draws=d.get("param_draws", 0), tiebreak=d.get("tiebreak", ""),
                         preseason=d.get("preseason", False))])


if __name__ == "__main__":
    main()
