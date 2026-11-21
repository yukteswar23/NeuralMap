import json
from pathlib import Path

import pytest

from neuralmap.synth import synth_run
from neuralmap.agent import tools
from neuralmap.cli import main

TOOL_NAMES = ["run_summary", "list_layers", "layer_stats", "alerts", "roles", "neuron", "cluster", "find_neurons", "edges", "census_diff", "receptive_field", "figures", "measurement_definition"]

@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("run") / "run"
    synth_run(path, steps=40, every=10, neurons=3000)
    return path

def test_tools_are_json_with_provenance(run_dir):
    calls = {
        "run_summary": {}, "list_layers": {}, "layer_stats": {"layer": "embed"},
        "alerts": {}, "roles": {}, "neuron": {"neuron_id": "embed:0"},
        "cluster": {"cluster_id": "0"}, "find_neurons": {"criterion": "silent"},
        "edges": {"neuron_id": "embed:0"}, "census_diff": {},
        "receptive_field": {"neuron_id": "embed:0"}, "figures": {},
        "measurement_definition": {"name": "silent"},
    }
    for name in TOOL_NAMES:
        result = getattr(tools, name)(run_dir, **calls[name])
        json.dumps(result)
        assert "provenance" in result or "error" in result

def test_neuron_validation_and_find_criteria(run_dir):
    assert "error" in tools.neuron(run_dir, neuron_id="bogus")
    silent = tools.find_neurons(run_dir, criterion="silent")
    assert all(row["flags"] & 1 for row in silent.get("neurons", []))
    active = tools.find_neurons(run_dir, criterion="most_active", limit=10)
    vals = [row["mean_abs"] for row in active["neurons"]]
    assert vals == sorted(vals, reverse=True)
    assert tools.find_neurons(run_dir, criterion="layer", value="embed")["neurons"]
    assert tools.find_neurons(run_dir, criterion="cluster", value=0)["neurons"]

def test_census_diff_and_cli(run_dir, capsys):
    diff = tools.census_diff(run_dir)
    assert diff["neurons"]
    assert "cluster_changes" in diff
    assert main(["query", "run_summary", "--run", str(run_dir)]) == 0
    json.loads(capsys.readouterr().out)
    assert main(["query", "neuron", "--run", str(run_dir), "--arg", "neuron_id=bad"]) == 2
