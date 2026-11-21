from neuralmap.synth import synth_run
from neuralmap.report import generate_report


def test_report(tmp_path):
    d = synth_run(tmp_path / "s", steps=300, every=10)
    files = generate_report(d)
    names = {f.name for f in files}
    for n in ["loss", "grad_norm_heatmap", "dead_fraction_heatmap", "update_ratio", "attention_entropy", "activation_histograms"]:
        assert f"{n}.pdf" in names and f"{n}.png" in names
    assert not any(n.startswith("census_") or n.startswith("cluster_activity_") or
                   n.startswith("support_top_patches_") for n in names)
    md = (d / "report" / "atlas.md").read_text(encoding="utf-8")
    assert "Layer atlas" in md and "vanishing_grad" in md and "previous-token" in md


def test_report_entropy_in_unit_interval(tmp_path):
    import json
    from neuralmap.report import attention_entropy_data
    from neuralmap.recorder import RunReader
    d = synth_run(tmp_path / "s", steps=100, every=10)
    frames = RunReader(d).get_frames()
    data = attention_entropy_data(frames, ["blocks.0.attn", "blocks.1.attn"])
    assert data and all(((v >= 0) & (v <= 1)).all() for v in data.values())


def test_report_meta_only(tmp_path):
    import json
    d = tmp_path / "m"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"name": "x"}), encoding="utf-8")
    files = generate_report(d)
    md = (d / "report" / "atlas.md").read_text(encoding="utf-8")
    assert files and "no frames recorded" in md and not any(f.suffix == ".png" for f in files)


def test_report_single_frame_and_null_grads(tmp_path):
    import json
    d = synth_run(tmp_path / "s", steps=10, every=10)  # exactly one frame
    files = generate_report(d)
    assert {"loss.png", "update_ratio.png", "dead_fraction_heatmap.png"} <= {f.name for f in files}
    # null out all grads: grad heatmap skipped and not captioned
    lines = [json.loads(l) for l in (d / "frames.ndjson").read_text().splitlines()]
    for fr in lines:
        for st in fr["layers"].values():
            st["grad_norm"] = None
    (d / "frames.ndjson").write_text("\n".join(json.dumps(f) for f in lines) + "\n", encoding="utf-8")
    files = generate_report(d, d / "r2")
    assert "grad_norm_heatmap.png" not in {f.name for f in files}
    assert "grad_norm_heatmap" not in (d / "r2" / "atlas.md").read_text(encoding="utf-8")


def test_atlas_md_marks_head_roles_as_hypotheses(tmp_path):
    import json
    d = synth_run(tmp_path / "s", steps=20, every=10)
    roles = {"blocks.0.attn": {"role": "attention: x", "evidence": "e", "hypothesis": True,
                               "heads": [{"head": 0, "role": "previous-token head", "evidence": "prev=0.81",
                                          "hypothesis": True},
                                         {"head": 1, "role": "legacy head", "evidence": "e"}]}}
    (d / "roles.json").write_text(json.dumps(roles), encoding="utf-8")
    generate_report(d)
    md = (d / "report" / "atlas.md").read_text(encoding="utf-8")
    rows = [l for l in md.splitlines() if "[head " in l]
    assert len(rows) == 2 and all(r.rstrip(" |").endswith("yes") for r in rows)


def test_report_census_figures_and_provenance(tmp_path):
    d = synth_run(tmp_path / "s", steps=40, every=10, neurons=180)
    files = generate_report(d)
    names = {p.name for p in files}
    for stem in ("census_projection_u1u2", "census_projection_u1u3", "cluster_activity_heatmap",
                 "census_diagnostics"):
        assert f"{stem}.pdf" in names and f"{stem}.png" in names
    md = (d / "report" / "atlas.md").read_text(encoding="utf-8")
    assert "Neuron census" in md and "Census provenance" in md and "Final cluster summary" in md
    assert "docs/measurements.md" in md


def test_report_projection_subsample_is_deterministic():
    import numpy as np
    from neuralmap.report import _subsample_rows
    a = _subsample_rows(30_000, seed=17)
    b = _subsample_rows(30_000, seed=17)
    assert len(a) == 20_000 and np.array_equal(a, b)


def test_report_uses_computer_modern_style():
    from matplotlib import font_manager
    from neuralmap.report import STYLE
    assert STYLE["font.family"] == "serif"
    assert STYLE["font.serif"] == ["cmr10"]
    assert STYLE["mathtext.fontset"] == "cm"
    assert font_manager.findfont("cmr10", fallback_to_default=False).lower().endswith("cmr10.ttf")


def test_report_support_top_patches_for_image_probe(tmp_path):
    import pytest
    torch = pytest.importorskip("torch")
    from torch import nn
    import neuralmap

    model = nn.Sequential(nn.Conv2d(1, 2, 3, padding=1), nn.ReLU())
    probe = torch.rand(4, 1, 8, 8)
    session = neuralmap.watch(model, every=1, run_dir=tmp_path / "vision", serve=False,
                              census_every=1, probe=probe)
    for _ in range(2):
        model(probe)
        session.step(inputs=probe)
    session.close()
    files = generate_report(tmp_path / "vision")
    assert any(p.name.startswith("support_top_patches_0") and p.suffix == ".png" for p in files)
