from neuralmap.synth import synth_run
from neuralmap.report import generate_report


def test_report(tmp_path):
    d = synth_run(tmp_path / "s", steps=300, every=10)
    files = generate_report(d)
    names = {f.name for f in files}
    for n in ["loss", "grad_norm_heatmap", "dead_fraction_heatmap", "update_ratio", "attention_entropy", "activation_histograms"]:
        assert f"{n}.pdf" in names and f"{n}.png" in names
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
