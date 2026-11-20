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
