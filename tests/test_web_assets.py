import re
import shutil
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1] / "neuralmap" / "web"
NODE_TESTS = Path(__file__).resolve().parent / "web"


def _node():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    return node

def test_index_and_importmap():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert '"three": "./vendor/three.module.js"' in html and 'src="./src/main.js"' in html
    assert "http://" not in html and "https://" not in html      # fully offline
    assert 'href="./src/style.css"' in html and (WEB / "src" / "style.css").is_file()
    for mod in ("hud.js", "timeline.js", "inspector.js", "charts.js", "series.js"):
        assert (WEB / "src" / mod).is_file(), mod
    sim = (WEB / "simulation.html").read_text(encoding="utf-8")
    assert 'src="./src/simulation-main.js"' in sim and 'href="./src/simulation.css"' in sim
    assert "@poetengineer__" in sim and "Uiverse.io / adamgiebl" in sim
    assert 'id="open-simulation"' in html

def test_all_relative_imports_resolve():
    for js in (WEB / "src").rglob("*.js"):
        for spec in re.findall(r"""from\s+['"](\.[^'"]+)['"]""", js.read_text(encoding="utf-8")):
            assert (js.parent / spec).resolve().exists(), f"{js.name}: {spec}"
    for js in (WEB / "vendor").rglob("*.js"):
        for spec in re.findall(r"""from\s+['"](\.[^'"]+)['"]""", js.read_text(encoding="utf-8")):
            assert (js.parent / spec).resolve().exists(), f"{js.name}: {spec}"

def test_js_syntax():
    import subprocess
    node = _node()
    for js in (WEB / "src").rglob("*.js"):
        r = subprocess.run([node, "--check", str(js)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


def test_layout_and_store_logic(tmp_path):
    """Exercise the pure modules (layout.js, store.js, data.js parsing) in node against a synth graph."""
    import json, subprocess
    node = _node()
    from neuralmap.synth import synth_run
    run = synth_run(tmp_path / "run", steps=60, every=10)
    src = (WEB / "src").as_uri()
    script = tmp_path / "check.mjs"
    script.write_text(f"""
import {{ readFileSync }} from 'node:fs';
import {{ computeLayout, footprint, SPACING }} from '{src}/layout.js';
import {{ Store }} from '{src}/store.js';
import {{ parseNdjson }} from '{src}/data.js';
const graph = JSON.parse(readFileSync({json.dumps(str(run / "graph.json"))}, 'utf8'));
const frames = parseNdjson(readFileSync({json.dumps(str(run / "frames.ndjson"))}, 'utf8'));
const L = computeLayout(graph);
const ys = L.order.map((id) => L.get(id).y);
const out = {{
  n: L.size, spacing: ys.every((y, i) => i === 0 || ys[i - 1] - y >= SPACING - 1e-9),   // >= base gap (wide layers get more)
  top: L.order[0], widths: [...L.values()].every((b) => b.w >= 2 && b.w <= 10),
  // wide kinds get a larger footprint than a non-wide layer with the same unit count
  attnWider: L.get('blocks.0.attn').w > footprint({{ kind: 'linear', n_units: 4 }}) && L.get('blocks.0.attn').w >= 6,
  embedWider: L.get('embed').w > L.get('blocks.0.norm1').w,
  skips: L.skips,
}};
const s = new Store(); const seen = [];
for (const t of ['graph', 'frame', 'frames', 'cursor', 'select']) s.addEventListener(t, () => seen.push(t));
s.setMeta({{}}, true); s.setGraph(graph); s.setFrames(frames);
out.cursorFollows = s.cursor === frames.length - 1 && s.follow;
s.setCursor(0); out.unfollow = !s.follow && s.current().step === frames[0].step;
s.addFrame(frames[2]);           // duplicate step must not grow the list
out.dedupe = s.frames.length === frames.length;
out.hist = s.history('head', 'grad_norm').length === frames.length;
s.select('head', 3); out.sel = s.selection.layer === 'head' && s.selection.unit === 3;
out.events = [...new Set(seen)].sort();
console.log(JSON.stringify(out));
""", encoding="utf-8")
    r = subprocess.run([node, str(script)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["n"] == len(json.loads((run / "graph.json").read_text())["nodes"])
    assert out["spacing"] and out["widths"] and out["attnWider"] and out["embedWider"] and out["top"] == "embed"
    assert {"src": "embed", "dst": "blocks.1.norm1"} in out["skips"]
    assert out["cursorFollows"] and out["unfollow"] and out["dedupe"] and out["hist"] and out["sel"]
    assert out["events"] == ["cursor", "frame", "frames", "graph", "select"]


def test_node_unit_suites():
    """DataClient (mock fetch + EventSource: gap fills, reconnects, retries) and Store unit tests."""
    import subprocess
    node = _node()
    files = sorted(str(f) for f in NODE_TESTS.glob("*.test.mjs"))
    assert files
    r = subprocess.run([node, "--test", *files], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]


def test_vendored_fonts_and_katex():
    """KaTeX (MIT) and Instrument Sans (OFL) are vendored, linked, and every referenced woff2 exists."""
    kx = WEB / "vendor" / "katex"
    for f in ("katex.min.js", "katex.min.css", "LICENSE"):
        assert (kx / f).is_file(), f
    assert "MIT" in (kx / "LICENSE").read_text(encoding="utf-8")
    css = (kx / "katex.min.css").read_text(encoding="utf-8")
    woff2 = set(re.findall(r"url\((fonts/[^)]+\.woff2)\)", css))
    assert len(woff2) >= 19 and {"fonts/KaTeX_Main-Regular.woff2", "fonts/KaTeX_Math-Italic.woff2"} <= woff2
    for f in woff2:
        assert (kx / f).is_file(), f
    inst = WEB / "fonts" / "instrument-sans"
    for w in (400, 500, 600):
        assert (inst / f"instrument-sans-latin-{w}-normal.woff2").is_file(), w
    assert "SIL Open Font License" in (inst / "OFL.txt").read_text(encoding="utf-8")
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert 'href="./vendor/katex/katex.min.css"' in html and 'src="./vendor/katex/katex.min.js"' in html
    style = (WEB / "src" / "style.css").read_text(encoding="utf-8")
    for url in re.findall(r'url\("([^"]+)"\)', style):
        assert (WEB / "src" / url).resolve().is_file(), url


def test_no_bloom_or_postprocessing():
    """Spec §2: no bloom in either theme; the post-processing addons are not shipped."""
    assert not (WEB / "vendor" / "addons" / "postprocessing").exists()
    for js in (WEB / "src").rglob("*.js"):
        text = js.read_text(encoding="utf-8")
        assert "UnrealBloomPass" not in text and "EffectComposer" not in text, js.name
