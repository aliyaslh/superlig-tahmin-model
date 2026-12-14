"""Mutasyon testi: kodun geçici bir kopyasına kasıtlı hata sokar, test paketinin yakalayıp yakalamadığını raporlar.
Kullanım: .venv/bin/python tools/mutation.py <geçici_klasör>
Proje dosyalarına dokunmaz; kopya <geçici_klasör>/proj altında oluşturulur."""
import os, shutil, subprocess, sys
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = os.path.join(os.path.abspath(sys.argv[1]), "proj")
MUT = [
 ("M1 gradyan işareti (de, ev golleri)", "tahmin.py", "g[2 + n:] = -np.bincount(ai, gh, n)", "g[2 + n:] = +np.bincount(ai, gh, n)"),
 ("M1b gradyan g[1] ihmal (0)", "tahmin.py", "g[1] = gh.sum()", "g[1] = 0.0"),
 ("M2 score_matrix tau 0-0 işareti", "tahmin.py", "M[0, 0] *= max(1 - lh * la * rho", "M[0, 0] *= max(1 + lh * la * rho"),
 ("M2b score_matrix tau 1-1 kaldır", "tahmin.py", "M[1, 1] *= max(1 - rho, 1e-6)", "pass"),
 ("M2c rho fit tau 0-1 işareti", "tahmin.py", "tau[m01] = 1 + Lh[m01] * r", "tau[m01] = 1 - Lh[m01] * r"),
 ("M3 topsis maliyet yönü ters", "tahmin.py", 'best = np.where(np.array(types) == "benefit", V.max(0), V.min(0))', 'best = np.where(np.array(types) == "benefit", V.max(0), V.max(0))'),
 ("M3b performance_index kaydırma kaldır", "tahmin.py", "X = X - X.min(0) + 1e-3", "X = X"),
 ("M4 run.py k//G <-> k%G", "run.py", "return k // G, k % G", "return k % G, k // G"),
 ("M5 lookahead fit_strength +30g", "tahmin.py", 'played = [m for m in matches if m["hg"] is not None and m["date"] < t0]', 'played = [m for m in matches if m["hg"] is not None and m["date"] <= t0 + dt.timedelta(days=30)]'),
 ("M5b lookahead h2h_branch", "tahmin.py", 'if m["date"] < t0]', 'if m["date"] <= t0 + dt.timedelta(days=30)]'),
 ("M5c lookahead team_kpis", "tahmin.py", 'cur = [m for m in matches if m["season"] == season and m["hg"] is not None and m["date"] < t0]\n    st =', 'cur = [m for m in matches if m["season"] == season and m["hg"] is not None]\n    st ='),
 ("M5d lookahead context_adjust", "tahmin.py", 'if not e["date_dt"] or e["date_dt"] > t0:', 'if not e["date_dt"]:'),
 ("M6 outcome_probs G/M yer değiştir", "tahmin.py", "np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum()", "np.triu(M, 1).sum(), np.trace(M), np.tril(M, -1).sum()"),
 ("M7 lambdas dT işareti (deplasman)", "tahmin.py", 'la = k["ba"] - gp * k["dT"]', 'la = k["ba"] + gp * k["dT"]'),
 ("M8 context ctx_a savunma işareti", "tahmin.py", 'ctx_a = ch[0] - ca[1], ca[0] - ch[1]', 'ctx_a = ch[0] - ca[1], ca[0] + ch[1]'),
 ("M9 coach ağırlık düşürme kaldır", "tahmin.py", 'w * cfg["coach_prev_factor"], w)', 'w, w)'),
 ("M10 promoted prior kaldır", "tahmin.py", 'if t not in prev:', 'if False:'),
 ("M11 postponed tanımı ters", "run.py", "return match_date < now - grace", "return match_date >= now - grace"),
 ("M11b postponed toleransı yok", "run.py", "return match_date < now - grace", "return match_date < now"),
 ("M18 olay tarih doğrulaması yok", "tahmin.py", "except (TypeError, ValueError):\n            warnings.warn(f\"{tag}: tarih", "except ZeroDivisionError:\n            warnings.warn(f\"{tag}: tarih"),
 ("M20 şema: type kontrolü yok", "tahmin.py", 'if e["type"] not in EVENT_TYPES:', "if False:"),
 ("M21 şema: delta sınırı yok", "tahmin.py", "or abs(v) > EVENT_MAX_DELTA:", "or False:"),
 ("M22 şema: coach delta kuralı yok", "tahmin.py", 'if e["type"] == "coach" and (e["att_delta"] or e["def_delta"]):', "if False:"),
 ("M23 şema: çift coach uyarısı yok", "tahmin.py", "if abs((e[\"date_dt\"] - d0).days) <= 14:", "if False:"),
 ("E1 eval: seçim test sezonunu görüyor", "evaluate.py", 'train = [r for r in rows if r["s"] < s]', 'train = [r for r in rows if r["s"] <= s]'),
 ("E2 eval: sıcaklık yönü ters", "evaluate.py", "q = np.power(np.clip(p, EPS, 1), 1.0 / temp)", "q = np.power(np.clip(p, EPS, 1), temp)"),
 ("E3 eval: bootstrap blok yerine sabit", "evaluate.py", "boot = sums[pick].sum(1) / cnts[pick].sum(1)", "boot = np.full(n_boot, d.mean())"),
 ("E4 eval: ECE mutlak değersiz", "evaluate.py", "ece += m.sum() / len(P) * abs(pm - ym)", "ece += m.sum() / len(P) * (pm - ym)"),
 ("E5 eval: logloss yanlış sınıf", "evaluate.py", "P[np.arange(len(o)), o], EPS", "P[np.arange(len(o)), 0], EPS"),
 ("P1 pi: güncelleme işareti ters", "tahmin.py", "R[h][0] += psi * lam", "R[h][0] -= psi * lam"),
 ("P2 pi: ev sahibinin deplasman puanı", "tahmin.py", "g_hat = _pi_expected_gd(R[h][0]) - _pi_expected_gd(R[a][1])", "g_hat = _pi_expected_gd(R[h][1]) - _pi_expected_gd(R[a][1])"),
 ("P3 pi: maç sonrası değeri kaydet", "tahmin.py", "        pre[match_key(m)] = float(g_hat)\n", ""),
 ("P4 ordered logit eşik sırası", "tahmin.py", "c2 = c1 + abs(d)", "c2 = c1 - abs(d)"),
 ("P5 üretim: anlamlılık yok sayıldı", "evaluate.py", '"gamma_perf": ch["gp"] if use_comb else 0.0,', '"gamma_perf": ch["gp"],'),
 ("S1 ikili puan yok sayıldı", "run.py", "-mini_gd[s], -mini_p[s], -pts[s]))", "-mini_gd[s], -pts[s]))"),
 ("S2 genel averaj ikili averajdan önce", "run.py", "(-rnd[s], -gf[s], -(gf[s] - ga[s]), -mini_gd[s], -mini_p[s], -pts[s])", "(-rnd[s], -gf[s], -mini_gd[s], -mini_p[s], -(gf[s] - ga[s]), -pts[s])"),
 ("S3 mini tablo tüm rakipleri sayar", "run.py", "mini_p = (HP * eq).sum(2)", "mini_p = HP.sum(2)"),
 ("S4 önem: grup içi koşullama yok", "run.py", "    if grp is None:\n        return float(hit[cond].mean())", "    if True:\n        return float(hit[cond].mean())"),
 ("S5 önem: kazanma/kaybetme ters", "run.py", '("away", i_a, 2, 0)', '("away", i_a, 0, 2)'),
 ("S6 Hessian ridge eksik", "tahmin.py", "    H[2:, 2:] += 2 * lam * np.eye(2 * n)\n", ""),
 ("S7 çekilişler belirsizliği yok sayar", "tahmin.py", 'X = rng.multivariate_normal(m["x"], m["cov"], size=K, method="cholesky")', 'X = np.tile(m["x"], (K, 1))'),
 ("S8 sezon başı: ilk maçtan sonra kur", "run.py", 't_fit = min(m["date"] for m in remaining) - dt.timedelta(days=1)', 't_fit = max(m["date"] for m in remaining)'),
 ("C1 olay ölçeği yok sayılır", "tahmin.py", 'f = cfg.get("event_delta_scale", 1.0) * cfg["event_k"]', 'f = cfg["event_k"]'),
 ("C2 hoca olayları birleştirilmez", "evaluate.py", "(e[\"date_dt\"] - out[-1][\"date_dt\"]).days < days:\n            continue", "(e[\"date_dt\"] - out[-1][\"date_dt\"]).days < days:\n            pass"),
 ("C3 hoca seçimi test sezonunu görür", "evaluate.py", "train = [x for x in SEASONS if x < s]\n        f = min(COACH", "train = [x for x in SEASONS if x <= s]\n        f = min(COACH"),
 ("M19 team/type zorunluluğu yok", "tahmin.py", 'if not e.get("team") or not e.get("type"):', "if False:"),
 ("M12 pick_next postponed yok say", "run.py", 'if not r.get("postponed")', 'if True'),
 ("M13 run.py beraberlik puanı 0", "run.py", "pa = np.where(ag > hg, 3, np.where(hg == ag, 1, 0))\n        S_pts", "pa = np.where(ag > hg, 3, 0)\n        S_pts"),
 ("M14 AHP RI(8) yanlış", "tahmin.py", "8: 1.41", "8: 1.32"),
 ("M15 h2h büzülme kaldır", "tahmin.py", 'R_h=num_h / (sw + k), R_a=num_a / (sw + k)', 'R_h=num_h / (sw + 1e-9), R_a=num_a / (sw + 1e-9)'),
 ("M16 yarı ömür ağırlığı yok", "tahmin.py", 'w = 0.5 ** (age / cfg["half_life_days"])', 'w = np.ones_like(age)'),
 ("M17 ev avantajı deplasmana", "tahmin.py", 'la = mu + att[ai] - de[hi]\n        Lh, La', 'la = mu + hm + att[ai] - de[hi]\n        Lh, La'),
]
for name, f, old, new in MUT:
    if os.path.exists(Q): shutil.rmtree(Q)
    shutil.copytree(P, Q, ignore=shutil.ignore_patterns(".venv", "output", "dash", "__pycache__", "_qa_raw"))
    os.symlink(os.path.join(P, ".venv"), os.path.join(Q, ".venv"))
    src = open(os.path.join(Q, f), encoding="utf-8").read()
    assert src.count(old) == 1, (name, src.count(old))
    open(os.path.join(Q, f), "w", encoding="utf-8").write(src.replace(old, new))
    r = subprocess.run([os.path.join(P, ".venv/bin/python"), "-m", "pytest", "-q", "-rf", "--tb=no"], cwd=Q, capture_output=True, text=True)
    fails = [l.split(" ")[1] for l in r.stdout.splitlines() if l.startswith("FAILED")]
    last = r.stdout.strip().splitlines()[-1]
    print(f"{name:40s} | {'YAKALANDI' if r.returncode else 'KAÇTI'} | {fails[:3]} | {last}")
