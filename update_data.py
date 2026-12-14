"""Güncel sezon (ve isteğe bağlı geçmiş sezonlar) sonuçlarını fixturedownload.com'dan indirir.
Kullanım: python update_data.py            # sadece güncel sezon
          python update_data.py --all      # 2019'dan bu yana tüm sezonlar
"""
import json, os, subprocess, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
CURRENT = 2026
years = range(2019, CURRENT + 1) if "--all" in sys.argv else [CURRENT]
for y in years:
    url = f"https://fixturedownload.com/feed/json/super-lig-{y}"
    raw = subprocess.run(["curl", "-sfL", "-m", "60", url], capture_output=True, check=True).stdout
    data = json.loads(raw)  # HTML/boş gelirse burada hata verir, eski dosya korunur
    with open(os.path.join(ROOT, "data", f"sl_{y}.json"), "wb") as fh:
        fh.write(raw)
    print(y, len(data), "maç,", sum(m["HomeTeamScore"] is not None for m in data), "oynanmış")
