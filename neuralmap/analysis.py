"""Analysis engine: alerts (measured facts), role labels (with evidence) and top-k activating inputs.

Measured facts carry hypothesis=False; heuristic interpretations carry hypothesis=True.

Non-finite activations or gradients raise exploding_grad and a non-finite loss raises nonfinite_loss.
With mixed precision, a GradScaler overflow step (skipped by the scaler) trips them too when it is
the sampled step.
"""
from __future__ import annotations

import math
import statistics
from collections import Counter, deque

from .protocol import Alert, Frame, Graph, LayerStats


def _finite(x) -> bool:
    return x is not None and math.isfinite(x)


def _fmt(x) -> str:
    return "n/a" if x is None else f"{x:.1e}"


class Analyzer:
    def __init__(self, graph: Graph, dead_k: int = 5, spike_window: int = 20):
        self.graph = graph
        self.dead_k = dead_k
        self.spike_window = spike_window
        self._kind = {n.id: n.kind for n in graph.nodes}
        self._order = [n.id for n in graph.nodes]
        self._dead_run: dict[str, int] = {}
        self._sat_run: dict[str, int] = {}
        self._active: set[tuple[str | None, str]] = set()
        self._losses: deque = deque(maxlen=spike_window)
        self._loss_scale = 0.0  # largest |loss| seen
        self._last: dict = {}  # layer id -> latest LayerStats

    @staticmethod
    def _bump(runs: dict, lid: str, cond: bool) -> int:
        runs[lid] = runs.get(lid, 0) + 1 if cond else 0
        return runs[lid]

    def _set(self, step, layer, kind, cond, message, evidence, out):
        key = (layer, kind)
        if cond:
            if key not in self._active:
                self._active.add(key)
                out.append(Alert(step=step, layer=layer, kind=kind, message=message, evidence=evidence))
        else:
            self._active.discard(key)

    def update(self, frame: Frame) -> list[Alert]:
        out: list[Alert] = []
        k = self.dead_k
        layers = {lid: s for lid, s in frame.layers.items() if isinstance(s, LayerStats)}  # defensive
        grads = [s.grad_norm for s in layers.values() if _finite(s.grad_norm)]
        median = statistics.median(grads) if len(grads) >= 3 else None
        for lid, s in layers.items():
            self._last[lid] = s
            dead_n = self._bump(self._dead_run, lid, s.dead_frac > 0.5)
            sat_n = self._bump(self._sat_run, lid, s.sat_frac > 0.5)
            self._set(frame.step, lid, "dead", dead_n >= k,
                      f"{lid}: {s.dead_frac:.0%} of units dead for {k} sampled steps",
                      {"dead_frac": s.dead_frac, "frames": k}, out)
            self._set(frame.step, lid, "saturated", sat_n >= k,
                      f"{lid}: {s.sat_frac:.0%} of units saturated for {k} sampled steps",
                      {"sat_frac": s.sat_frac, "frames": k}, out)
            g = s.grad_norm
            if g is not None:
                vanish = g < 1e-7 or (median is not None and g < median / 1000)
                explode = s.nonfinite or (median is not None and g > 100 * median)
            else:
                vanish, explode = False, bool(s.nonfinite)
            self._set(frame.step, lid, "vanishing_grad", vanish,
                      f"{lid}: gradient vanishing (norm {_fmt(g)})",
                      {"grad_norm": g, "median_grad_norm": median}, out)
            self._set(frame.step, lid, "exploding_grad", explode,
                      f"{lid}: gradient exploding" + (" (non-finite values)" if s.nonfinite else f" (norm {_fmt(g)})"),
                      {"grad_norm": g, "median_grad_norm": median, "nonfinite": bool(s.nonfinite)}, out)
            u = s.update_ratio
            self._set(frame.step, lid, "stalled", u is not None and u < 1e-5,
                      f"{lid}: weights stalled (update ratio {_fmt(u)})",
                      {"update_ratio": u}, out)
        loss = frame.loss
        self._set(frame.step, None, "nonfinite_loss", loss is not None and not math.isfinite(loss),
                  f"loss is non-finite ({loss})", {"loss": str(loss)}, out)
        if _finite(loss):
            spike, ev = False, {}
            if len(self._losses) >= 10:
                mean = statistics.fmean(self._losses)
                std = statistics.pstdev(self._losses)
                # also require 1% of the run's loss scale, so noise on a near-zero loss is not a spike
                spike = loss - mean > max(3 * std, 0.01 * self._loss_scale)
                ev = {"loss": loss, "mean": mean, "std": std, "window": len(self._losses)}
            self._set(frame.step, None, "loss_spike", spike,
                      f"loss spiked to {loss:.3g} (recent mean {ev.get('mean', 0):.3g})", ev, out)
            self._losses.append(loss)
            self._loss_scale = max(self._loss_scale, abs(loss))
        else:
            self._active.discard((None, "loss_spike"))
        frame.alerts.extend(out)
        return out

    @staticmethod
    def _head_role(attn: dict, h: int) -> dict:
        def g(name):
            v = attn.get(name) or []
            x = v[h] if h < len(v) else None
            return 0.0 if x is None else x
        prev, diag, first, ent = g("prev"), g("diag"), g("first"), g("entropy")
        e = f"entropy={ent:.2f}"
        if prev > 0.4:
            role, ev = "previous-token head", f"prev={prev:.2f}, {e}"
        elif diag > 0.5:
            role, ev = "self/current-token head", f"diag={diag:.2f}, {e}"
        elif first > 0.5:
            role, ev = "attention-sink head", f"first={first:.2f}, {e}"
        elif ent > 0.9 or ent < 0.3:
            role = "broad averaging head" if ent > 0.9 else "sharp/focused head"
            ev = e
        else:
            role = "mixed head"
            ev = f"prev={prev:.2f}, diag={diag:.2f}, first={first:.2f}, {e}"
        return {"head": h, "role": role, "evidence": ev, "hypothesis": True}

    def roles(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for lid in self._order:
            s = self._last.get(lid)
            if not isinstance(s, LayerStats):
                continue
            kind = self._kind[lid]
            if (lid, "dead") in self._active:
                out[lid] = {"role": "dead layer", "hypothesis": False,
                            "evidence": f"dead={s.dead_frac:.0%} for {self.dead_k}+ sampled steps"}
            elif (lid, "vanishing_grad") in self._active:
                out[lid] = {"role": "gradient bottleneck", "hypothesis": False,
                            "evidence": f"grad={_fmt(s.grad_norm)}"}
            elif (lid, "exploding_grad") in self._active:
                out[lid] = {"role": "unstable (exploding gradients)", "hypothesis": False,
                            "evidence": f"grad={_fmt(s.grad_norm)}, nonfinite={bool(s.nonfinite)}"}
            elif (lid, "saturated") in self._active:
                out[lid] = {"role": "saturated", "hypothesis": False,
                            "evidence": f"sat={s.sat_frac:.0%} for {self.dead_k}+ sampled steps"}
            elif (lid, "stalled") in self._active:
                out[lid] = {"role": "stalled (weights not updating)", "hypothesis": False,
                            "evidence": f"upd={_fmt(s.update_ratio)}"}
            elif kind == "attention" and not (s.attn and s.attn.get("entropy")):
                out[lid] = {"role": "attention (no pattern data)", "hypothesis": False,
                            "evidence": f"no attention statistics recorded; dead={s.dead_frac:.0%}"}
            elif kind == "attention":
                heads = [self._head_role(s.attn, h) for h in range(len(s.attn["entropy"]))]
                counts = Counter(h["role"] for h in heads)  # insertion order = first head with each role
                # a single specialised head is more informative than a majority of "mixed" ones
                named = {r: c for r, c in counts.items() if r != "mixed head"} or counts
                top = max(named.values())
                common = next(r for r, c in named.items() if c == top)
                out[lid] = {"role": f"attention: {common}", "hypothesis": True,
                            "evidence": f"{len(heads)} heads: " + ", ".join(f"{c} {r}" for r, c in counts.items()),
                            "heads": heads}
            elif s.dead_frac > 0.5 or s.sat_frac > 0.5:
                # over threshold but not yet for dead_k sampled steps: report it, never call it healthy
                what, frac, run = (("dying", s.dead_frac, self._dead_run.get(lid, 0)) if s.dead_frac > 0.5
                                   else ("saturating", s.sat_frac, self._sat_run.get(lid, 0)))
                out[lid] = {"role": f"{what} {kind}", "hypothesis": False,
                            "evidence": f"{'dead' if what == 'dying' else 'sat'}={frac:.0%} for {run} of "
                                        f"{self.dead_k} sampled steps needed for an alert"}
            else:
                out[lid] = {"role": f"healthy {kind}", "hypothesis": False,
                            "evidence": f"dead={s.dead_frac:.0%}, grad={_fmt(s.grad_norm)}, upd={_fmt(s.update_ratio)}"}
        return out


class TopK:
    def __init__(self, k: int = 8):
        self.k = k
        self._d: dict[str, dict[int, list[dict]]] = {}

    def offer(self, layer: str, unit: int, value: float, step: int, sample) -> None:
        if not _finite(value):
            return
        lst = self._d.setdefault(layer, {}).setdefault(int(unit), [])
        if len(lst) >= self.k and value <= lst[-1]["value"]:
            return
        lst.append({"value": float(value), "step": step, "sample": sample})
        lst.sort(key=lambda e: -e["value"])
        del lst[self.k:]

    def to_dict(self) -> dict:
        return {layer: {str(u): [dict(e) for e in v] for u, v in units.items()}
                for layer, units in self._d.items()}
