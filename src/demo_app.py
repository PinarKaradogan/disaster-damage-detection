"""Phase 7 local demo: pick an xBD test image (or upload a PRE/POST pair) and get a damage map.

python -m src.demo_app            # then open http://127.0.0.1:7860

No extra packages: Python's standard-library HTTP server + the Phase 5 two-stage pipeline with the
settings frozen in the Phase 6 protocol (U-Net threshold 0.9, split erosion 4; ResNet34 early fusion).
Listens on 127.0.0.1 only.

Test images are shown for qualitative inspection only: the frozen models run on the one image the user
picks, its ground-truth damage is drawn next to the prediction, and no metric is computed or stored, so
the one-shot Phase 6 test results are not affected.
"""
import argparse
import base64
import functools
import io
import json
import re
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from PIL import Image

from src.data.constants import LABEL_MAP
from src.data.dataset import ROOT
from src.evaluation.disaster_analysis import DISASTER_TYPE
from src.evaluation.two_stage import (CLASS_NAMES, DAMAGE_COLORS, DEFAULT_CLASSIFIER, DEFAULT_UNET, MIN_AREA,
                                      draw_damage, gt_instances, load_models, run_two_stage)

THRESHOLD, SPLIT_EROSION = 0.9, 4
MAX_BODY_BYTES = 40 * 1024 * 1024
TEST_DIR = "data/test/images"
TEST_LIST = "splits/standard/test_images.txt"
THUMB_SIZE = 192
LABELS_TR = {"no-damage": "Hasarsız", "minor-damage": "Hafif hasar",
             "major-damage": "Ağır hasar", "destroyed": "Yıkılmış"}
TYPES_TR = {"flooding": "sel", "wind": "rüzgâr", "fire": "yangın", "earthquake": "deprem",
            "tsunami": "tsunami", "volcano": "volkan"}
ID_PATTERN = re.compile(r"^[a-z0-9-]+_\d{8}$")


class DemoError(ValueError):
    """A problem with the user's input, shown on the page."""


def decode_image(data_url):
    if not isinstance(data_url, str) or "," not in data_url:
        raise DemoError("Görüntü okunamadı")
    try:
        image = Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1], validate=True)))
        image.load()
    except Exception as exc:
        raise DemoError("Görüntü okunamadı (PNG veya JPG yükleyin)") from exc
    return image.convert("RGB")


def check_pair(pre, post):
    if pre.size != post.size:
        raise DemoError(f"PRE ve POST aynı boyutta olmalı ({pre.size[0]}×{pre.size[1]} ≠ {post.size[0]}×{post.size[1]})")
    width, height = pre.size
    if width % 32 or height % 32 or not 256 <= min(width, height) <= max(width, height) <= 2048:
        raise DemoError("Görüntü kenarları 32'nin katı ve 256–2048 piksel olmalı (xBD: 1024×1024)")


def missing_checkpoints(project_root=ROOT):
    """Checkpoint paths (relative to the project) that are not on disk."""
    return [path for path in (DEFAULT_UNET, DEFAULT_CLASSIFIER) if not (Path(project_root) / path).is_file()]


# ---------------------------------------------------------------- test images
def pair_files(image_id, project_root=ROOT):
    base = Path(project_root) / TEST_DIR
    return base / f"{image_id}_pre_disaster.png", base / f"{image_id}_post_disaster.png"


def gt_counts(image_id, project_root=ROOT):
    """Labelled buildings per damage class (un-classified left out), read from the test label file."""
    path = Path(project_root) / "data/test/labels" / f"{image_id}_post_disaster.json"
    if not path.is_file():
        return {}
    features = json.loads(path.read_text(encoding="utf-8"))["features"]["xy"]
    counts = Counter(f["properties"].get("subtype") for f in features)
    return {name: counts.get(name, 0) for name in CLASS_NAMES}


@functools.lru_cache(maxsize=4)
def _catalog(root):
    root = Path(root)
    listed = root / TEST_LIST
    if listed.is_file():
        ids = [line.strip() for line in listed.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        ids = sorted(p.name[: -len("_pre_disaster.png")] for p in (root / TEST_DIR).glob("*_pre_disaster.png"))
    items = []
    for image_id in ids:
        if not ID_PATTERN.match(image_id) or not all(f.is_file() for f in pair_files(image_id, root)):
            continue
        disaster = image_id.rsplit("_", 1)[0]
        counts = gt_counts(image_id, root)
        items.append(dict(id=image_id, disaster=disaster, type=TYPES_TR.get(DISASTER_TYPE.get(disaster), ""),
                          buildings=sum(counts.values()), damaged=sum(v for k, v in counts.items() if k != "no-damage")))
    return items


def catalog(project_root=ROOT):
    """Test images whose PRE and POST files are both on disk, with labelled building counts."""
    return _catalog(str(Path(project_root).resolve()))


def catalog_pair(image_id, project_root=ROOT):
    if not isinstance(image_id, str) or image_id not in {item["id"] for item in catalog(project_root)}:
        raise DemoError("Bilinmeyen test görüntüsü")
    pre_path, post_path = pair_files(image_id, project_root)
    return Image.open(pre_path).convert("RGB"), Image.open(post_path).convert("RGB")


@functools.lru_cache(maxsize=1024)
def _thumbnail(root, image_id):
    _, post_path = pair_files(image_id, root)
    image = Image.open(post_path).convert("RGB")
    image.thumbnail((THUMB_SIZE, THUMB_SIZE))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=82)
    return buffer.getvalue()


def thumbnail(image_id, project_root=ROOT):
    """Small JPEG of the POST image, for the picker."""
    if image_id not in {item["id"] for item in catalog(project_root)}:
        raise DemoError("Bilinmeyen test görüntüsü")
    return _thumbnail(str(Path(project_root).resolve()), image_id)


def ground_truth(image_id, post, project_root=ROOT):
    """POST image with the labelled damage drawn on it, and the labelled counts per class."""
    labels, buildings = gt_instances(image_id, post.size, project_root=project_root, source="test")
    detections = [dict(component=b["index"], predicted_class=LABEL_MAP[b["damage"]])
                  for b in buildings if b["damage"] in LABEL_MAP]
    counts = Counter(b["damage"] for b in buildings if b["damage"] in LABEL_MAP)
    return draw_damage(post, labels, detections, boxes=False), counts


# ---------------------------------------------------------------- prediction
def to_data_url(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def predict_pair(pre, post, unet, classifier, device, *, test_id=None, project_root=ROOT):
    check_pair(pre, post)
    started = time.perf_counter()
    labels, detections = run_two_stage(pre, post, unet, classifier, device, threshold=THRESHOLD,
                                       min_area=MIN_AREA, split_erosion=SPLIT_EROSION)
    seconds = round(time.perf_counter() - started, 2)
    counts = Counter(d["predicted_damage"] for d in detections)
    truth, truth_counts = ground_truth(test_id, post, project_root) if test_id else (None, None)
    rows = []
    for i, name in enumerate(CLASS_NAMES):
        row = dict(name=LABELS_TR[name], key=name, count=counts.get(name, 0),
                   color="rgb({},{},{})".format(*DAMAGE_COLORS[i]))
        if truth_counts is not None:
            row["truth"] = truth_counts.get(name, 0)
        rows.append(row)
    result = dict(overlay=to_data_url(draw_damage(post, labels, detections)), pre=to_data_url(pre),
                  buildings=len(detections), seconds=seconds, counts=rows, test_id=test_id)
    if truth is not None:
        result.update(truth=to_data_url(truth), truth_buildings=sum(truth_counts.values()))
    return result


def page_html(project_root=ROOT):
    note = "" if catalog(project_root) else (
        f"Test görüntüleri bulunamadı ({TEST_DIR}). Kendi PRE/POST görüntülerinizi yükleyebilirsiniz.")
    return PAGE.replace("{{NOTE}}", note).encode("utf-8")


def make_handler(unet, classifier, device, project_root=ROOT):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        def _send(self, status, body, content_type, cache="no-store"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                return self._send(200, page_html(project_root), "text/html; charset=utf-8")
            if path == "/catalog":
                return self._json(200, dict(images=catalog(project_root)))
            if path.startswith("/thumb/") and path.endswith(".jpg"):
                try:
                    body = thumbnail(unquote(path[len("/thumb/"):-len(".jpg")]), project_root)
                except DemoError:
                    return self._send(404, b"not found", "text/plain")
                return self._send(200, body, "image/jpeg", cache="max-age=3600")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/predict":
                return self._send(404, b"not found", "text/plain")
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY_BYTES:
                return self._json(413, dict(error="İstek çok büyük (en çok 40 MB)"))
            try:
                request = json.loads(self.rfile.read(length))
                test_id = request.get("test_id")
                if test_id:
                    pre, post = catalog_pair(test_id, project_root)
                else:
                    pre, post = decode_image(request.get("pre")), decode_image(request.get("post"))
                self._json(200, predict_pair(pre, post, unet, classifier, device, test_id=test_id,
                                             project_root=project_root))
            except DemoError as exc:
                self._json(400, dict(error=str(exc)))
            except (json.JSONDecodeError, AttributeError):
                self._json(400, dict(error="Geçersiz istek"))
            except Exception as exc:  # unexpected: keep the page usable and show the reason
                self._json(500, dict(error=f"Beklenmeyen hata: {exc}"))

        def _json(self, status, payload):
            self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

    return Handler


def main(argv=None):
    import torch
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)
    missing = missing_checkpoints()
    if missing:
        raise SystemExit("Demo başlatılamadı: model ağırlıkları bulunamadı:\n"
                         + "\n".join(f"  - {ROOT / path}" for path in missing)
                         + "\nBu dosyalar git'te yok; Faz 4/5 eğitim klasörlerinden ya da yedekten kopyalayın.")
    items = catalog()
    if items:
        print(f"Test görüntüleri: {len(items)}", flush=True)
    else:
        print(f"Uyarı: test görüntüleri bulunamadı ({ROOT / TEST_DIR}); yalnızca yükleme çalışır.", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Modeller yükleniyor ({device}) ...", flush=True)
    unet, classifier, meta = load_models(device)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(unet, classifier, device))
    print(f"Demo hazır: http://127.0.0.1:{args.port}  (durdurmak için Ctrl+C)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


PAGE = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hasar Tespiti Demo</title>
<style>
:root{--bg:#F6F4EF;--card:#FFFDF8;--ink:#14213D;--muted:#4A5568;--line:#DDD6C8;--accent:#B4531E}
@media (prefers-color-scheme:dark){:root{--bg:#10192E;--card:#18243F;--ink:#F1EEE7;--muted:#B8C2D6;--line:#2B3A5C;--accent:#E8884E}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,Segoe UI,Arial,sans-serif}
main{max-width:1200px;margin:0 auto;padding:32px 16px}h1{font-size:28px;margin:0 0 4px}h2{font-size:18px;margin:0 0 12px}
p.lead{color:var(--muted);margin:0 0 24px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px;margin-bottom:20px}
.row{display:flex;flex-wrap:wrap;gap:16px;align-items:end}label{display:flex;flex-direction:column;gap:6px;font-weight:600;font-size:14px}
select,input{font:inherit;color:inherit;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:8px;max-width:100%}
button{font:inherit;font-weight:600;background:var(--accent);color:#fff;border:0;border-radius:8px;padding:10px 18px;cursor:pointer}
button.ghost{background:transparent;color:var(--ink);border:1px solid var(--line);padding:6px 12px}
button:disabled{opacity:.6;cursor:default}.muted{color:var(--muted);font-size:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:12px;margin:16px 0}
.tile{background:var(--bg);border:2px solid var(--line);border-radius:10px;padding:6px;cursor:pointer;text-align:left;color:var(--ink);font-weight:400}
.tile img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:6px;display:block;background:var(--line)}
.tile .cap{font-size:12px;margin-top:4px;line-height:1.35;overflow-wrap:anywhere}.tile.sel{border-color:var(--accent);box-shadow:0 0 0 2px var(--accent)}
.pager{display:flex;gap:12px;align-items:center}
.images{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}figure{margin:0}
figure img{width:100%;border-radius:8px;border:1px solid var(--line);display:block}figcaption{font-size:14px;color:var(--muted);margin-top:6px}
table{border-collapse:collapse;margin-top:14px;font-size:14px}th,td{padding:6px 14px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}.sw{width:14px;height:14px;border-radius:3px;display:inline-block;vertical-align:-2px;margin-right:8px}
#status{color:var(--muted);min-height:24px}.err{color:#C0392B}details{margin-top:8px}summary{cursor:pointer;font-weight:600}
</style></head><body><main>
<h1>Afet sonrası bina hasarı — demo</h1>
<p class="lead">U-Net afet öncesi görüntüde binaları bulur, sınıflandırıcı her binanın hasarını öncesi/sonrası çiftinden tahmin eder.
Test görüntüsünde tahmin, gerçek hasar etiketiyle yan yana gösterilir.</p>
<div class="card">
<h2>1. Test verisinden bir görüntü seçin</h2>
<div class="row">
<label>Afet (isteğe bağlı filtre)<select id="disaster"><option value="">Tümü</option></select></label>
<label>Sırala<select id="sort"><option value="id">Ada göre</option><option value="damaged">En çok hasarlı bina</option><option value="buildings">En çok bina</option></select></label>
<span class="muted" id="count"></span></div>
<div class="grid" id="grid"></div>
<div class="pager"><button class="ghost" id="prev">‹ Önceki</button><span class="muted" id="page"></span><button class="ghost" id="next">Sonraki ›</button></div>
<details><summary>veya kendi PRE/POST görüntünüzü yükleyin</summary><div class="row" style="margin-top:12px">
<label>PRE (afet öncesi)<input type="file" id="pre" accept="image/png,image/jpeg"></label>
<label>POST (afet sonrası)<input type="file" id="post" accept="image/png,image/jpeg"></label></div></details>
<div class="row" style="margin-top:16px"><button id="run" disabled>Hasar haritası çıkar</button><span class="muted" id="chosen">Henüz görüntü seçilmedi</span></div>
<p id="status" role="status">{{NOTE}}</p></div>
<div class="card" id="result" hidden>
<h2 id="rtitle">2. Sonuç</h2>
<div class="images"><figure><img id="img-pre" alt="Afet öncesi görüntü"><figcaption>PRE — afet öncesi</figcaption></figure>
<figure id="fig-truth"><img id="img-truth" alt="Afet sonrası görüntü üzerinde gerçek hasar etiketleri"><figcaption id="truth-cap"></figcaption></figure>
<figure><img id="img-out" alt="Afet sonrası görüntü üzerinde tahmin edilen hasar haritası"><figcaption id="summary"></figcaption></figure></div>
<table id="counts"></table></div>
<p class="muted" style="font-size:13px">Ayarlar Faz 6 protokolündekiyle aynı: eşik 0,9, bina ayırma 4 · Sınıflandırıcı: ResNet34 early fusion ·
Test görüntüleri yalnızca görsel inceleme içindir; metrik hesaplanmaz, raporlanan test sonuçları değişmez · Yalnızca bu bilgisayarda çalışır.</p>
</main><script>
const $ = id => document.getElementById(id);
const PER_PAGE = 18;
let images = [], view = [], page = 0, selected = null;
const read = f => new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = no; r.readAsDataURL(f); });
const uploads = () => $('pre').files[0] && $('post').files[0];
function refreshRun() {
  $('run').disabled = !(selected || uploads());
  $('chosen').textContent = selected ? `Seçilen: ${selected}` : uploads() ? 'Yüklenen PRE/POST çifti' : 'Henüz görüntü seçilmedi';
}
function applyView() {
  const d = $('disaster').value, key = $('sort').value;
  view = images.filter(i => !d || i.disaster === d);
  if (key !== 'id') view.sort((a, b) => b[key] - a[key] || a.id.localeCompare(b.id));
  page = 0; render();
}
function render() {
  const pages = Math.max(1, Math.ceil(view.length / PER_PAGE));
  page = Math.min(page, pages - 1);
  $('count').textContent = `${view.length} test görüntüsü`;
  $('page').textContent = `${page + 1} / ${pages}`;
  $('prev').disabled = page === 0; $('next').disabled = page >= pages - 1;
  $('grid').innerHTML = view.slice(page * PER_PAGE, (page + 1) * PER_PAGE).map(i =>
    `<button class="tile${i.id === selected ? ' sel' : ''}" data-id="${i.id}" title="${i.id}">
      <img loading="lazy" src="/thumb/${i.id}.jpg" alt="${i.id} afet sonrası önizleme">
      <div class="cap"><b>${i.disaster}</b> #${i.id.slice(-4)}<br>${i.buildings} bina · ${i.damaged} hasarlı</div></button>`).join('');
}
$('grid').onclick = e => {
  const tile = e.target.closest('.tile'); if (!tile) return;
  selected = tile.dataset.id === selected ? null : tile.dataset.id;
  if (selected) { $('pre').value = ''; $('post').value = ''; }
  render(); refreshRun();
};
$('prev').onclick = () => { page--; render(); };
$('next').onclick = () => { page++; render(); };
$('disaster').onchange = applyView; $('sort').onchange = applyView;
['pre', 'post'].forEach(id => $(id).onchange = () => { if (uploads()) { selected = null; render(); } refreshRun(); });
fetch('/catalog').then(r => r.json()).then(data => {
  images = data.images;
  const names = [...new Set(images.map(i => i.disaster))].sort();
  $('disaster').innerHTML += names.map(n => {
    const t = images.find(i => i.disaster === n).type;
    return `<option value="${n}">${n}${t ? ' (' + t + ')' : ''}</option>`;
  }).join('');
  applyView();
});
$('run').onclick = async () => {
  if (!selected && !uploads()) return;
  $('run').disabled = true; $('status').className = ''; $('status').textContent = 'Çalışıyor…';
  try {
    const body = selected ? {test_id: selected} : {pre: await read($('pre').files[0]), post: await read($('post').files[0])};
    const res = await fetch('/predict', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Hata');
    const truth = !!data.truth;
    $('rtitle').textContent = data.test_id ? `2. Sonuç — ${data.test_id}` : '2. Sonuç — yüklenen görüntü';
    $('img-pre').src = data.pre; $('img-out').src = data.overlay;
    $('fig-truth').hidden = !truth;
    if (truth) { $('img-truth').src = data.truth; $('truth-cap').textContent = `Gerçek hasar — ${data.truth_buildings} etiketli bina`; }
    $('summary').textContent = `Tahmin — ${data.buildings} bina adayı, ${data.seconds} sn`;
    $('counts').innerHTML = `<tr><th>Hasar sınıfı</th>${truth ? '<th>Gerçek</th>' : ''}<th>Tahmin</th></tr>` + data.counts.map(c =>
      `<tr><td><span class="sw" style="background:${c.color}"></span>${c.name}</td>${truth ? `<td>${c.truth}</td>` : ''}<td><b>${c.count}</b></td></tr>`).join('');
    $('result').hidden = false; $('status').textContent = '';
    $('result').scrollIntoView({behavior: 'smooth', block: 'start'});
  } catch (e) { $('status').className = 'err'; $('status').textContent = e.message; }
  finally { refreshRun(); }
};
</script></body></html>"""


if __name__ == "__main__":
    main()
