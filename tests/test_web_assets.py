import re
from pathlib import Path
WEB = Path(__file__).resolve().parents[1] / "neuralmap" / "web"

def test_index_and_importmap():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert '"three": "./vendor/three.module.js"' in html and 'src="./src/main.js"' in html
    assert "http://" not in html and "https://" not in html      # fully offline

def test_all_relative_imports_resolve():
    for js in (WEB / "src").rglob("*.js"):
        for spec in re.findall(r"""from\s+['"](\.[^'"]+)['"]""", js.read_text(encoding="utf-8")):
            assert (js.parent / spec).resolve().exists(), f"{js.name}: {spec}"
    for js in (WEB / "vendor").rglob("*.js"):
        for spec in re.findall(r"""from\s+['"](\.[^'"]+)['"]""", js.read_text(encoding="utf-8")):
            assert (js.parent / spec).resolve().exists(), f"{js.name}: {spec}"

def test_js_syntax():
    import shutil, subprocess
    node = shutil.which("node")
    if not node: return
    for js in (WEB / "src").rglob("*.js"):
        r = subprocess.run([node, "--check", str(js)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


def test_layout_and_store_logic(tmp_path):
    """Exercise the pure modules (layout.js, store.js, data.js parsing) in node against a synth graph."""
    import json, shutil, subprocess
    node = shutil.which("node")
    if not node: return
    from neuralmap.synth import synth_run
    run = synth_run(tmp_path / "run", steps=60, every=10)
    src = (WEB / "src").as_uri()
    script = tmp_path / "check.mjs"
    script.write_text(f"""
import {{ readFileSync }} from 'node:fs';
import {{ computeLayout, SPACING }} from '{src}/layout.js';
import {{ Store }} from '{src}/store.js';
import {{ parseNdjson }} from '{src}/data.js';
const graph = JSON.parse(readFileSync({json.dumps(str(run / "graph.json"))}, 'utf8'));
const frames = parseNdjson(readFileSync({json.dumps(str(run / "frames.ndjson"))}, 'utf8'));
const L = computeLayout(graph);
const ys = L.order.map((id) => L.get(id).y);
const out = {{
  n: L.size, spacing: ys.every((y, i) => i === 0 || Math.abs(ys[i - 1] - y - SPACING) < 1e-9),
  top: L.order[0], widths: [...L.values()].every((b) => b.w >= 2 && b.w <= 10),
  attnWider: L.get('blocks.0.attn').w > L.get('blocks.0.norm1').w / 2 && L.get('blocks.0.attn').w >= 6,
  skips: L.skips,
}};
const s = new Store(); const seen = [];
for (const t of ['graph', 'frame', 'cursor', 'select']) s.addEventListener(t, () => seen.push(t));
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
    assert out["spacing"] and out["widths"] and out["attnWider"] and out["top"] == "embed"
    assert {"src": "embed", "dst": "blocks.1.norm1"} in out["skips"]
    assert out["cursorFollows"] and out["unfollow"] and out["dedupe"] and out["hist"] and out["sel"]
    assert out["events"] == ["cursor", "frame", "graph", "select"]
