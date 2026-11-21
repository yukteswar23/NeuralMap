"""Evidence-grounded NeuralMap run analysis using the optional Anthropic SDK."""
from __future__ import annotations

import json
from pathlib import Path

from . import tools as query_tools
from .annotations import AnnotationStore

SYSTEM = """You are NeuralMap's run analyst. Use the provided read-only tools to inspect the recorded run.
Support every factual claim with tool evidence. Never describe edge scores as causal; they are
magnitude heuristics. Clearly label probe-conditioned findings and limitations. If evidence is
insufficient, say so. Use the annotate tool only for concise findings tied to explicit evidence."""

_REQUIRED = {"neuron": ("neuron_id",), "cluster": ("cluster_id",),
             "layer_stats": ("layer",), "find_neurons": ("criterion",),
             "edges": ("neuron_id",), "receptive_field": ("neuron_id",),
             "measurement_definition": ("name",)}
_PROPS = {
    "run_summary": {}, "list_layers": {}, "layer_stats": {"layer": ("string", "Layer identifier"),
                                                              "last": ("integer", "Number of recent frames")},
    "alerts": {"kind": ("string", "Optional alert kind")}, "roles": {},
    "neuron": {"neuron_id": ("string", "Canonical layer_id:index")},
    "cluster": {"cluster_id": ("integer", "Persistent cluster id"), "census": ("integer", "Census index; -1 is latest")},
    "find_neurons": {"criterion": ("string", "silent, most_active, highest_grad, layer, or cluster"),
                     "value": ("string", "Layer or cluster value"), "limit": ("integer", "Maximum result count"),
                     "census": ("integer", "Census index; -1 is latest")},
    "edges": {"neuron_id": ("string", "Canonical layer_id:index"), "hops": ("integer", "Graph hops")},
    "census_diff": {"a": ("integer", "Earlier census index"), "b": ("integer", "Later census index"),
                    "top": ("integer", "Maximum neuron changes")},
    "receptive_field": {"neuron_id": ("string", "Canonical layer_id:index")},
    "figures": {}, "measurement_definition": {"name": ("string", "Measurement heading")},
}


def _client():
    """Create the Anthropic client lazily; missing credentials/dependency means unavailable."""
    from anthropic import Anthropic
    return Anthropic()


def _make_tool(name, run_dir, tool_calls):
    from anthropic import beta_tool

    props = _PROPS[name]
    schema = {"type": "object", "properties": {
        key: {"type": typ, "description": desc} for key, (typ, desc) in props.items()},
        "required": list(_REQUIRED.get(name, ())), "additionalProperties": False}

    def invoke(**kwargs):
        call = {"name": name, "args": kwargs}
        tool_calls.append(call)
        result = query_tools.TOOLS[name]["function"](Path(run_dir), **kwargs)
        call["result"] = result
        return json.dumps(result, allow_nan=False)

    invoke.__name__ = name
    invoke.__doc__ = query_tools.TOOLS[name]["doc"]
    return beta_tool(invoke, name=name, description=invoke.__doc__, input_schema=schema)


def ask(question: str, run_dir: Path, model="claude-opus-5-5", effort="medium", *, client=None):
    """Ask a question about a run, citing tool evidence and optionally writing annotations."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must not be empty")
    run_dir = Path(run_dir)
    client = client or _client()
    calls = []
    added = []
    registered = [_make_tool(name, run_dir, calls) for name in query_tools.TOOLS]

    from anthropic import beta_tool
    def annotate(target: dict, text: str, evidence: list):
        call = {"name": "annotate", "args": {"target": target, "text": text, "evidence": evidence}}
        calls.append(call)
        item = AnnotationStore(run_dir).add(target, text, evidence, author="agent")
        added.append(item)
        result = {"annotation_id": item["id"]}
        call["result"] = result
        return json.dumps(result)
    annotate.__name__ = "annotate"
    annotate.__doc__ = "Save an evidence-backed annotation on a run, layer, neuron, or cluster."
    registered.append(beta_tool(annotate, input_schema={"type": "object", "properties": {
        "target": {"type": "object", "description": "Annotation target"},
        "text": {"type": "string", "description": "Concise finding"},
        "evidence": {"type": "array", "items": {"type": "object"}, "description": "Tool evidence"}},
        "required": ["target", "text", "evidence"], "additionalProperties": False}))

    runner = client.beta.messages.tool_runner(
        model=model, max_tokens=16000, max_iterations=12,
        output_config={"effort": effort}, tools=registered, system=SYSTEM,
        messages=[{"role": "user", "content": question}],
    )
    texts = []
    refusal = False
    for message in runner:
        stop = getattr(message, "stop_reason", None)
        refusal = refusal or stop == "refusal"
        content = getattr(message, "content", [])
        for block in content:
            if isinstance(block, dict):
                block_type, text = block.get("type"), block.get("text")
            else:
                block_type, text = getattr(block, "type", None), getattr(block, "text", None)
            if block_type == "refusal":
                refusal = True
            if text:
                texts.append(text)
    return {"answer": "\n".join(texts).strip(), "annotations": added,
            "tool_calls": calls, "refusal": refusal}
