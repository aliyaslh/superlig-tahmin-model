"""Paneli Claude'dan bağımsız statik siteye çevirir: site/index.html + site/data/*.json.

dash/index.html, Claude panel altyapısının `dash` nesnesine (dash.data, dash.draw, dash.colors,
dash.setLink) ve tasarım değişkenlerine (--cds-*, --color-*) dayanıyor. Bu betik aynı sayfayı
küçük bir yerel `dash` uyarlayıcısı ve varsayılan stil değişkenleriyle sarar; veriyi
output/dash/*.json dosyalarından okur. Kullanım: python build_site.py
"""
import glob, json, os, shutil

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "dash", "index.html")
DATA = os.path.join(ROOT, "output", "dash")
OUT = os.path.join(ROOT, "site")
D3 = "https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"

STYLE = """
:root {
  --font-anthropic-sans: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --font-anthropic-serif: Georgia, "Times New Roman", serif;
  --color-bg: #faf9f5; --color-fg: #1f1e1d; --color-fg-muted: #6b6a66; --color-panel: #ffffff;
  --color-border-line: #e5e3dc; --color-ok: #3f8a4f; --color-bad: #b9483a; --color-warn: #b7832f;
  --cds-chart-muted: #c9c6bd; --cds-chart-axis: #8a887f; --cds-chart-grid: #ecebe5;
  --cds-border: #e5e3dc; --cds-surface-popover: #ffffff; --cds-text-secondary: #6b6a66;
  --cds-shadow-popover: 0 4px 16px rgba(0,0,0,.12);
  --cds-font-size-title: 1.75rem; --cds-font-size-heading: 1.2rem; --cds-font-size-body: 1rem;
  --cds-font-size-caption: .85rem; --cds-font-weight-medium: 600;
  --cds-gap-xs: 4px; --cds-gap-sm: 8px; --cds-gap-md: 12px; --cds-gap-lg: 20px;
  --cds-pad-xs: 4px; --cds-pad-sm: 6px; --cds-pad-md: 10px; --cds-pad-lg: 16px; --cds-radius: 8px;
}
@media (prefers-color-scheme: dark) {
  :root {
    --color-bg: #1c1b19; --color-fg: #ecebe6; --color-fg-muted: #a3a19a; --color-panel: #262522;
    --color-border-line: #3a3935; --cds-chart-muted: #55534e; --cds-chart-axis: #8a887f;
    --cds-chart-grid: #33322e; --cds-border: #3a3935; --cds-surface-popover: #2c2b28; --cds-text-secondary: #a3a19a;
  }
}
body { margin: 0; background: var(--color-bg); }
main { max-width: 1180px; margin: 0 auto; padding: 24px 16px 48px; }
footer { max-width: 1180px; margin: 0 auto; padding: 0 16px 32px; font: .8rem var(--font-anthropic-sans); color: var(--color-fg-muted); }
"""

# Panel altyapısının bu sayfada kullanılan kısmının yerel karşılığı.
SHIM = """
(function () {
  const IDS = %s;
  const store = {}, fns = {};
  IDS.forEach((id) => { store[id] = { status: 'loading', data: null }; });
  function run(name) {
    const fn = fns[name]; if (!fn) return;
    document.querySelectorAll('[data-draw="' + name + '"]').forEach((el) => {
      try { fn(el); } catch (e) { console.error(name, e); }
    });
  }
  window.dash = {
    colors: ['#2f6fb0', '#c0563a', '#3f8a4f', '#8a5cb8', '#b7832f'],
    data: (id) => store[id] || { status: 'error', data: null },
    draw: (name, fn) => { if (fn) fns[name] = fn; run(name); },
    setLink: (id) => { history.replaceState(null, '', '#' + id); },
  };
  const all = () => Object.keys(fns).forEach(run);
  IDS.forEach((id) => {
    fetch('data/' + id + '.json', { cache: 'no-cache' })
      .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
      .then((j) => { store[id] = { status: 'ok', data: j.rows, meta: j.meta }; })
      .catch(() => { store[id] = { status: 'error', data: null }; })
      .finally(all);
  });
})();
"""


def build(out=OUT):
    with open(SRC, encoding="utf-8") as fh:
        body = fh.read()
    ids = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(DATA, "*.json")))
    if not ids:
        raise SystemExit("output/dash boş: önce run.py ve export_dash.py çalıştırın")
    # Başlıktaki meta etiketleri yalnız Claude paneli için; statik sitede gereksiz.
    body = "\n".join(l for l in body.splitlines() if not l.startswith('<meta name="dash-'))
    # Panel betikleri d3'e ihtiyaç duyar: hepsini d3 (defer) yüklendikten sonra, sırayla çalıştır.
    body = body.replace("<script>", '<script type="text/plain" data-deferred>')
    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Süper Lig sezon sonu tahminleri</title>
<meta name="description" content="Süper Lig şampiyonluk, Avrupa ve düşme olasılıkları: istatistiksel model ve sezon simülasyonu.">
<style>{STYLE}</style>
<script src="{D3}" defer></script>
<script>{SHIM % json.dumps(ids)}</script>
</head>
<body>
<main>
{body}
</main>
<footer>Yalnızca istatistiksel model tahminidir; bahis tavsiyesi değildir. Veriler her gün otomatik güncellenir.</footer>
<script>
window.addEventListener('DOMContentLoaded', () => {{
  document.querySelectorAll('script[data-deferred]').forEach((s) => {{
    const n = document.createElement('script'); n.textContent = s.textContent; s.replaceWith(n);
  }});
}});
</script>
</body>
</html>
"""
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "data"))
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(html)
    for i in ids:
        shutil.copy(os.path.join(DATA, i + ".json"), os.path.join(out, "data", i + ".json"))
    with open(os.path.join(out, "_headers"), "w") as fh:  # Cloudflare Pages: veri önbelleği kısa
        fh.write("/data/*\n  Cache-Control: public, max-age=300\n")
    return ids


if __name__ == "__main__":
    print("site/ hazır:", ", ".join(build()))
