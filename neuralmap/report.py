"""Headless report: publication-style matplotlib figures plus an atlas.md layer atlas."""
from __future__ import annotations

from pathlib import Path

import matplotlib
from matplotlib import font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .protocol import graph_from_dict  # noqa: E402
from .recorder import RunReader  # noqa: E402
from .census.schema import CensusReader  # noqa: E402

PALETTE = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#4DBEEE", "#A2142F"]
STYLE = {
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.grid": True,
    "axes.grid.axis": "both",
    "grid.color": "#E6E6E6",
    "grid.linewidth": 0.45,
    "grid.alpha": 1.0,
    "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
    "lines.linewidth": 1.0,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
}
DPI = 300
MAX_HIST_LAYERS = 12
_MAX_YTICKS = 40


def _save(fig, out_dir: Path, name: str, written: list[Path]) -> None:
    for ext in ("pdf", "png"):
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p, dpi=DPI, bbox_inches="tight")
        written.append(p)
    plt.close(fig)


def _series(frames, layer, key):
    """Per-frame value of a layer stat as float array (NaN where null/missing)."""
    out = []
    for f in frames:
        v = (f["layers"].get(layer) or {}).get(key)
        out.append(np.nan if v is None else float(v))
    return np.array(out, dtype=float)


def _ema(y, alpha=0.1):
    out, s = np.full_like(y, np.nan), None
    for i, v in enumerate(y):
        if np.isnan(v):
            continue
        s = v if s is None else alpha * v + (1 - alpha) * s
        out[i] = s
    return out


def _fig_loss(frames, steps, out_dir, written) -> bool:
    y = np.array([np.nan if f.get("loss") is None else f["loss"] for f in frames], float)
    if not np.isfinite(y).any():
        return False
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.plot(steps, y, color=PALETTE[0], lw=0.6, alpha=0.35, label="raw")
    ax.plot(steps, _ema(y), color=PALETTE[0], lw=1.2, label=r"EMA ($\alpha$=0.1)")
    ax.set_xlabel("training step")
    ax.set_ylabel("loss")
    ax.legend(frameon=False)
    _save(fig, out_dir, "loss", written)
    return True


def _heatmap(frames, steps, ids, key, out_dir, written, name, cbar_label, transform=None, vmin=None,
             vmax=None, cmap="viridis", clip_pct=None) -> bool:
    mat = np.vstack([_series(frames, i, key) for i in ids]) if ids else np.empty((0, len(frames)))
    if transform:
        with np.errstate(divide="ignore", invalid="ignore"):
            mat = transform(mat)
        mat[~np.isfinite(mat)] = np.nan
    if not ids or not np.isfinite(mat).any():
        return False
    if clip_pct:  # robust colour scale so one outlier layer does not wash out the rest
        vmin, vmax = np.nanpercentile(mat, clip_pct)
        if vmax <= vmin:
            vmax = vmin + 1e-9
    mat = np.ma.masked_invalid(mat)
    h = max(2.0, 0.17 * len(ids) + 0.8)
    fig, ax = plt.subplots(figsize=(4.8, h))
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("#e6e6e6")
    x0, x1 = steps[0], steps[-1]
    if x1 == x0:
        x0, x1 = x0 - 0.5, x1 + 0.5
    im = ax.imshow(mat, aspect="auto", cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest",
                   extent=[x0, x1, len(ids) - 0.5, -0.5])
    ax.set_yticks(range(len(ids)))
    ax.set_yticklabels(ids, fontsize=6)
    ax.set_xlabel("training step")
    ax.set_ylabel("layer (depth order)")
    for s in ax.spines.values():
        s.set_visible(True)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.04, extend="both" if clip_pct else "neither")
    cb.set_label(cbar_label)
    cb.outline.set_linewidth(0.6)
    _save(fig, out_dir, name, written)
    return True


def _fig_update_ratio(frames, steps, param_ids, out_dir, written) -> bool:
    if not param_ids:
        return False
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    ax.axhspan(1e-4, 1e-2, color="#bbbbbb", alpha=0.35, lw=0, zorder=0)
    ax.text(0.99, 8.5e-3, "typical (1e-4 to 1e-2)", transform=ax.get_yaxis_transform(), ha="right", va="top",
            fontsize=7, color="#444444")
    styles = ["-", "--", ":", "-."]
    mk = "o" if len(steps) == 1 else None
    for k, lid in enumerate(param_ids):
        y = _series(frames, lid, "update_ratio")
        y = np.where(y > 0, y, np.nan)
        ax.plot(steps, y, color=PALETTE[k % 5], ls=styles[(k // 5) % 4], lw=0.9, label=lid, marker=mk, ms=3)
    ax.set_yscale("log")
    ax.set_xlim(steps[0], steps[-1] if steps[-1] > steps[0] else steps[0] + 1)
    ax.set_xlabel("training step")
    ax.set_ylabel(r"update ratio $\|\Delta W\| / \|W\|$")
    ax.legend(frameon=False, fontsize=6.5, ncol=2 if len(param_ids) > 8 else 1,
              loc="center left", bbox_to_anchor=(1.01, 0.5))
    _save(fig, out_dir, "update_ratio", written)
    return True


def attention_entropy_data(frames, attn_ids) -> dict[str, np.ndarray]:
    """Final-frame per-head normalised entropy (H/log S in [0, 1]) for each attention layer with data."""
    data = {}
    for lid in attn_ids:
        a = (frames[-1]["layers"].get(lid) or {}).get("attn")
        if a and a.get("entropy"):
            data[lid] = np.array([np.nan if e is None else e for e in a["entropy"]], float)
    return data


def _fig_attention(frames, attn_ids, out_dir, written) -> bool:
    data = attention_entropy_data(frames, attn_ids)
    if not data:
        return False
    nh = max(len(v) for v in data.values())
    fig, ax = plt.subplots(figsize=(min(7.0, 2.2 + 0.9 * len(data) + 0.15 * nh * len(data)), 2.6))
    width = 0.8 / nh
    for h in range(nh):
        vals = [v[h] if h < len(v) else np.nan for v in data.values()]
        xs = np.arange(len(data)) + (h - (nh - 1) / 2) * width
        ax.bar(xs, vals, width * 0.92, color=PALETTE[h % len(PALETTE)], label=f"head {h}", lw=0)
        for x, v in zip(xs, vals):  # value labels keep near-zero (sharp) heads legible
            if np.isfinite(v):
                ax.text(x, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=5.5)
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels(list(data), rotation=20, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("normalised entropy")
    ax.set_xlabel("attention layer")
    ax.legend(frameon=False, ncol=min(nh, 4), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    _save(fig, out_dir, "attention_entropy", written)
    return True


def _fig_hists(frames, ids, out_dir, written) -> bool:
    final = frames[-1]["layers"]
    ids = [i for i in ids if final.get(i) and final[i].get("act_hist")][:MAX_HIST_LAYERS]
    if not ids:
        return False
    cols = min(4, len(ids))
    rows = -(-len(ids) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(1.9 * cols, 1.5 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for k, lid in enumerate(ids):
        ax = axes[k // cols][k % cols]
        ax.set_visible(True)
        s = final[lid]
        ax.stairs(s["act_hist"], s["hist_edges"], color=PALETTE[0], lw=0.8)
        ax.set_title(lid, fontsize=6.5, loc="left")
        ax.tick_params(labelsize=6)
        if k // cols == rows - 1 or k + cols >= len(ids):
            ax.set_xlabel("activation")
        if k % cols == 0:
            ax.set_ylabel("count")
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    _save(fig, out_dir, "activation_histograms", written)
    return True


def _subsample_rows(n: int, limit: int = 20_000, seed: int = 0) -> np.ndarray:
    """Sorted, deterministic row sample used by large projection figures."""
    if n <= limit:
        return np.arange(n, dtype=np.int64)
    return np.sort(np.random.default_rng(seed).choice(n, limit, replace=False))


def _census_reader(run_dir):
    reader = CensusReader(run_dir)
    index_path = reader.root / "index.json"
    if not index_path.is_file():
        return None, None
    import json
    index = json.loads(index_path.read_text(encoding="utf-8"))
    return reader, index


def _fig_census_projection(reader, index, out_dir, written):
    entries = index.get("censuses", [])
    if not entries:
        return []
    last_meta = reader.meta(entries[-1]["k"])
    layer_defs = last_meta.get("layers", [])
    layer_names = [layer["id"] for layer in layer_defs]
    figures = []
    captions = {}
    for axes_pair, suffix in [((0, 1), "u1u2"), ((0, 2), "u1u3")]:
        entry = entries[-1]
        pos = np.asarray(reader.array(entry["k"], "pos"), dtype=np.float32)
        layer = np.asarray(reader.array(entry["k"], "layer"))[:, 0].astype(int)
        cluster = np.asarray(reader.array(entry["k"], "cluster"))[:, 0].astype(int)
        rows = _subsample_rows(len(pos))
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
        for ax in axes:
            ax.grid(True, zorder=0)
        for layer_no, name in enumerate(layer_names):
            pick = rows[layer[rows] == layer_no]
            if len(pick):
                axes[0].scatter(pos[pick, axes_pair[0]], pos[pick, axes_pair[1]], s=1.2,
                                color=PALETTE[layer_no % len(PALETTE)], alpha=0.65, linewidths=0,
                                label=name, rasterized=True, zorder=2)
        axes[0].set_title("layer", loc="left")
        if len(rows):
            sc = axes[1].scatter(pos[rows, axes_pair[0]], pos[rows, axes_pair[1]], s=1.2,
                                 c=cluster[rows], cmap="tab20", alpha=0.7, linewidths=0,
                                 rasterized=True, zorder=2)
            fig.colorbar(sc, ax=axes[1], label="cluster", fraction=0.046, pad=0.03)
        axes[1].set_title("cluster", loc="left")
        axes[0].set_ylabel(f"u{axes_pair[1] + 1}")
        for ax in axes:
            ax.set_xlabel(f"u{axes_pair[0] + 1}")
            ax.set_aspect("equal", adjustable="datalim")
        if len(layer_names) <= 10:
            axes[0].legend(frameon=False, fontsize=5.5, loc="best", ncol=2)
        name = f"census_projection_{suffix}"
        _save(fig, out_dir, name, written)
        figures.append((name, f"Aligned census coordinates coloured by layer and cluster; {len(rows):,} of {len(pos):,} neurons shown (fixed seed 0 subsample, maximum 20,000)."))
    return figures


def _fig_cluster_activity(reader, index, out_dir, written):
    entries = index.get("censuses", [])
    if not entries:
        return False
    cluster_ids = sorted({int(c) for e in entries for c in reader.array(e["k"], "cluster")[:, 0]})
    if not cluster_ids:
        return False
    mat = np.full((len(cluster_ids), len(entries)), np.nan, dtype=float)
    lookup = {cid: i for i, cid in enumerate(cluster_ids)}
    for col, entry in enumerate(entries):
        labels = np.asarray(reader.array(entry["k"], "cluster"))[:, 0].astype(int)
        values = np.asarray(reader.array(entry["k"], "metrics"), dtype=float)[:, 0]
        for cid in np.unique(labels):
            vals = values[(labels == cid) & np.isfinite(values)]
            if len(vals):
                mat[lookup[int(cid)], col] = float(vals.mean())
    fig, ax = plt.subplots(figsize=(max(3.8, 0.65 * len(entries) + 1.6), max(2.4, 0.17 * len(cluster_ids) + 1.0)))
    cm = plt.get_cmap("viridis").copy()
    cm.set_bad("#E6E6E6")
    im = ax.imshow(np.ma.masked_invalid(mat), aspect="auto", interpolation="nearest", cmap=cm)
    ax.set_yticks(range(len(cluster_ids)))
    ax.set_yticklabels([str(c) for c in cluster_ids])
    ax.set_xticks(range(len(entries)))
    ax.set_xticklabels([str(e["step"]) for e in entries], rotation=30, ha="right")
    ax.set_xlabel("training step")
    ax.set_ylabel("persistent cluster id")
    fig.colorbar(im, ax=ax, label="mean |a| (probe)")
    _save(fig, out_dir, "cluster_activity_heatmap", written)
    return True


def _fig_census_diagnostics(reader, index, out_dir, written):
    entries = index.get("censuses", [])
    if not entries:
        return False
    steps = np.asarray([e["step"] for e in entries], float)
    keys = ["trustworthiness", "alignment_rms", "cluster_stability", "overhead_pct"]
    labels = ["trustworthiness", "alignment RMS", "mean cluster stability", "census overhead (%)"]
    values = []
    for e in entries:
        diag = e.get("diagnostics", {})
        clusters = reader.meta(e["k"]).get("clusters", [])
        stability = [c.get("stability") for c in clusters
                     if c.get("stability") is not None]
        values.append([diag.get("trustworthiness"), diag.get("alignment_rms"),
                       float(np.mean(stability)) if stability else None,
                       e.get("timings", {}).get("overhead_pct")])
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.0), squeeze=False)
    for i, ax in enumerate(axes.flat):
        y = np.asarray([np.nan if row[i] is None else float(row[i]) for row in values])
        if np.isfinite(y).any():
            ax.plot(steps, y, marker="o", ms=3, lw=0.9, color=PALETTE[i])
        ax.set_title(labels[i], loc="left")
        ax.set_xlabel("training step")
        ax.grid(True)
    _save(fig, out_dir, "census_diagnostics", written)
    return True


def _fig_support_patches(reader, run_dir, entry, out_dir, written):
    probe_meta_path = Path(run_dir) / "probe" / "meta.json"
    sheet_path = Path(run_dir) / "probe" / "sheet.png"
    if not probe_meta_path.is_file() or not sheet_path.is_file():
        return []
    import json
    import re
    meta = json.loads(probe_meta_path.read_text(encoding="utf-8"))
    sheet_meta = meta.get("sheet", {})
    if meta.get("input_kind") != "image" or not sheet_meta:
        return []
    image = plt.imread(sheet_path)
    tile_h, tile_w, cols = int(sheet_meta["tile_h"]), int(sheet_meta["tile_w"]), int(sheet_meta["cols"])
    layers = reader.meta(entry["k"]).get("layers", [])
    metrics = np.asarray(reader.array(entry["k"], "metrics"), dtype=float)
    tops = np.asarray(reader.array(entry["k"], "top"))
    boxes = np.asarray(reader.array(entry["k"], "box")).reshape(-1, 3, 4)
    results = []
    for layer in layers:
        if layer.get("kind") != "conv" or layer.get("box") != "support" or not layer.get("n"):
            continue
        start, count = int(layer["offset"]), int(layer["n"])
        ids = np.argsort(-metrics[start:start+count, 0], kind="stable")[:6] + start
        fig, axes = plt.subplots(len(ids), 3, figsize=(4.4, max(1.4, 1.25 * len(ids))), squeeze=False)
        for ridx, row in enumerate(ids):
            for j, ax in enumerate(axes[ridx]):
                sample = int(tops[row, j])
                sy, sx = divmod(sample, cols)
                y0, x0, y1, x1 = (int(v) for v in boxes[row, j])
                tile = image[sy*tile_h:(sy+1)*tile_h, sx*tile_w:(sx+1)*tile_w]
                patch = tile[y0:y1, x0:x1]
                if patch.size:
                    ax.imshow(patch)
                ax.set_title(f"{layer['id']}:{row-start}, probe {sample}", fontsize=5)
                ax.set_axis_off()
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", layer["id"])
        name = f"support_top_patches_{safe}"
        _save(fig, out_dir, name, written)
        results.append((name, f"Top probe patches for up to six {layer['id']} neurons, cropped to their measured support boxes."))
    return results


def _fmt(v, spec=".3g"):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, spec)


def _cell(s) -> str:
    return str(s if s is not None else "").replace("|", "\\|").replace("\n", " ")


def _table(header, rows) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(_cell(c) for c in r) + " |" for r in rows]
    return out


def _write_atlas(path, meta, graph, frames, roles, figures, census_index=None, census_meta=None) -> None:
    final = frames[-1] if frames else {"layers": {}, "step": 0, "loss": None}
    name = meta.get("name", "run")
    L = [f"# NeuralMap report: {name}", "", "## Run", ""]
    L += _table(["field", "value"], [[k, v] for k, v in meta.items()]) + [""]
    L += ["## Summary", "",
          f"- Parameters: {graph.param_count:,}" if graph else "- Parameters: –",
          f"- Recorded steps: {final.get('step', 0)} ({len(frames)} frames)",
          f"- Final loss: {_fmt(final.get('loss'), '.4f')}", ""]
    alerts = [a for f in frames for a in f.get("alerts", [])]
    L += ["## Alerts", ""]
    if alerts:
        L += _table(["step", "layer", "kind", "message"],
                    [[a["step"], a.get("layer") or "–", a["kind"], a["message"]] for a in alerts])
    else:
        L.append("No alerts were raised.")
    L += ["", "## Layer atlas", ""]
    rows = []
    for n in (graph.nodes if graph else []):
        st = final["layers"].get(n.id) or {}
        r = roles.get(n.id) or {}
        dead = st.get("dead_frac")
        rows.append([n.id, n.kind, n.n_units, "–" if dead is None else f"{100 * dead:.1f}",
                     _fmt(st.get("grad_norm")), _fmt(st.get("update_ratio")),
                     r.get("role", "–"), r.get("evidence", "–"), "yes" if r.get("hypothesis") else "no"])
        for h in r.get("heads", []):
            rows.append([f"{n.id}[head {h.get('head')}]", "head", "–", "–", "–", "–",
                         h.get("role", "–"), h.get("evidence", "–"),
                         "yes" if h.get("hypothesis", True) else "no"])
    L += _table(["id", "kind", "units", "final dead %", "grad norm", "update ratio", "role", "evidence",
                 "hypothesis"], rows)
    if not rows:
        L.append("No layer graph recorded.")
    if census_index and census_index.get("censuses"):
        entries = census_index["censuses"]
        L += ["", "## Neuron census", ""]
        L += _table(["step", "census", "neurons", "trustworthiness", "alignment RMS", "overhead %"], [
            [e["step"], e["k"], e["n"], e.get("diagnostics", {}).get("trustworthiness"),
             e.get("diagnostics", {}).get("alignment_rms"), e.get("timings", {}).get("overhead_pct")]
            for e in entries])
        provenance = census_index.get("provenance", {})
        L += ["", "Census provenance:", ""]
        L += _table(["field", "value"], [[k, v] for k, v in provenance.items()]) + [""]
        clusters = (census_meta or {}).get("clusters", [])
        if clusters:
            L += ["### Final cluster summary", ""]
            L += _table(["cluster", "neurons", "stability", "silhouette"], [
                [c.get("id"), c.get("size"), c.get("stability"), c.get("silhouette")] for c in clusters])
        L += ["", "Measurements follow the definitions in `docs/measurements.md`: fingerprint, mean_abs, silent, sat, grad, top inputs, edge score, co-firing neighbours, cluster, cluster stability, trustworthiness, alignment residual, support box, and live heatmap."]
    L += ["", "## Figures", ""]
    if not figures:
        L.append("No figures (no frames recorded)." if not frames else "No figures (no plottable data).")
    for fname, cap in figures:
        L.append(f"- ![{fname}]({fname}.png) **{fname}**: {cap}")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def generate_report(run_dir: Path, out_dir: Path | None = None) -> list[Path]:
    """Render figures (PDF+PNG, 300 dpi) and atlas.md for a run directory; return all written files."""
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir else run_dir / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    rd = RunReader(run_dir)
    meta, frames, roles = rd.get_meta(), rd.get_frames(), rd.get_roles()
    gd = rd.get_graph()
    graph = graph_from_dict(gd) if gd else None
    nodes = sorted(graph.nodes, key=lambda n: n.depth) if graph else []
    ids = [n.id for n in nodes]
    written: list[Path] = []
    figures: list[tuple[str, str]] = []
    # cmr10 ships with Matplotlib; fail loudly rather than silently substituting a different face.
    font_manager.findfont("cmr10", fallback_to_default=False)
    census_reader, census_index = _census_reader(run_dir)
    census_meta = (census_reader.meta(census_index["censuses"][-1]["k"])
                   if census_reader is not None and census_index.get("censuses") else None)
    if frames:
        steps = np.array([f["step"] for f in frames], float)
        param_ids = [n.id for n in nodes if n.params and np.isfinite(_series(frames, n.id, "update_ratio")).any()]
        grad_ids = [i for i in ids if np.isfinite(_series(frames, i, "grad_norm")).any()]
        attn_ids = [n.id for n in nodes if n.kind == "attention"]
        with plt.rc_context(STYLE):
            if _fig_loss(frames, steps, out_dir, written):
                figures.append(("loss", "Training loss versus step; thin line is the raw value, thick line the exponential moving average (alpha = 0.1)."))
            if _heatmap(frames, steps, grad_ids, "grad_norm", out_dir, written, "grad_norm_heatmap",
                        "log$_{10}$ ‖∇W‖$_2$", transform=np.log10, clip_pct=(2, 98)):
                figures.append(("grad_norm_heatmap", "Gradient norm per parametrised layer over training on a log10 scale (colour range clipped to the 2nd-98th percentile); grey cells have no recorded gradient."))
            if _heatmap(frames, steps, ids, "dead_frac", out_dir, written, "dead_fraction_heatmap",
                        "dead fraction", vmin=0, vmax=1, cmap="viridis"):
                figures.append(("dead_fraction_heatmap", "Fraction of dead units (never active) per layer over training, on a fixed 0-1 scale."))
            if _fig_update_ratio(frames, steps, param_ids, out_dir, written):
                figures.append(("update_ratio", "Per-layer update ratio on a log axis; the grey band marks the typical range 1e-4 to 1e-2."))
            if _fig_attention(frames, attn_ids, out_dir, written):
                figures.append(("attention_entropy", "Final normalised attention entropy per head, H/log S (0 = one-hot, 1 = uniform); low values indicate sharply focused heads."))
            if _fig_hists(frames, ids, out_dir, written):
                figures.append(("activation_histograms", "Activation histograms of the final recorded frame (up to 12 layers)."))
    if census_reader is not None and census_index and census_index.get("censuses"):
        with plt.rc_context(STYLE):
            figures.extend(_fig_census_projection(census_reader, census_index, out_dir, written))
            if _fig_cluster_activity(census_reader, census_index, out_dir, written):
                figures.append(("cluster_activity_heatmap", "Mean probe |a| for each persistent cluster across recorded censuses; viridis encodes activity."))
            if _fig_census_diagnostics(census_reader, census_index, out_dir, written):
                figures.append(("census_diagnostics", "Census trustworthiness, alignment RMS, mean cluster stability, and recorded census overhead versus training step."))
            if census_index["censuses"]:
                figures.extend(_fig_support_patches(census_reader, run_dir,
                                                    census_index["censuses"][-1], out_dir, written))
    atlas = out_dir / "atlas.md"
    _write_atlas(atlas, meta, graph, frames, roles, figures, census_index, census_meta)
    written.append(atlas)
    return written
