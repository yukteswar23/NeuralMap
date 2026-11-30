"""Tests for true 1-line auto-tracking and multimodal input representations."""
import torch
import torch.nn as nn
import torch.optim as optim
import pytest
import textwrap
from pathlib import Path

import neuralmap
from neuralmap.session import sample_reprs, Session
from neuralmap.cli import main
from neuralmap.recorder import RunReader


class TinyToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 8)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(8, 2)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def test_true_one_line_auto_tracking(tmp_path):
    """Test that Session(model, auto_step=True) steps automatically on optimizer.step()

    without the user needing to call nm.step().
    """
    model = TinyToyModel()
    opt = optim.SGD(model.parameters(), lr=0.01)

    # User simply watches the model (1-line integration)
    nm = neuralmap.watch(model, run_dir=tmp_path / "auto_run", serve=False, every=1, auto_step=True)

    initial_step = nm.step_count

    # Training loop with ZERO neuralmap calls
    for _ in range(3):
        x = torch.randn(4, 10)
        y = torch.tensor([0, 1, 0, 1])
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Verify that optimizer.step() triggered session steps automatically
    assert nm.step_count >= 3
    assert nm.step_count > initial_step

    nm.close()
    frames = RunReader(tmp_path / "auto_run").get_frames()
    assert len(frames) == 3 and all(f["loss"] is not None for f in frames)
    assert frames[-1]["live_image"]["modality"] == "tabular"


def test_multimodal_sample_reprs():
    """Test sample_reprs on vision, audio, tabular, and text inputs."""
    # 1. Vision (4D float)
    img_x = torch.randn(4, 3, 32, 32)
    reprs_img = sample_reprs(img_x, [0, 1])
    assert len(reprs_img) == 2
    assert "image" in reprs_img[0]

    # 2. Audio (2D float waveform)
    audio_x = {"input_values": torch.randn(4, 512)}
    reprs_audio = sample_reprs(audio_x, [0])
    assert len(reprs_audio) == 1
    assert reprs_audio[0]["kind"] == "audio"
    assert "image" in reprs_audio[0] and "waveform" in reprs_audio[0]

    # 3. Tabular (2D float features)
    tab_x = torch.randn(4, 16)
    reprs_tab = sample_reprs(tab_x, [0, 2])
    assert len(reprs_tab) == 2
    assert reprs_tab[0]["kind"] == "tabular" and "values" in reprs_tab[0]

    # 4. Text (2D integer tokens)
    tok_x = torch.randint(0, 1000, (4, 20))
    reprs_tok = sample_reprs(tok_x, [1])
    assert len(reprs_tok) == 1
    assert isinstance(reprs_tok[1], list)
    assert len(reprs_tok[1]) == 20

    # 5. Dict wrapping (Hugging Face style)
    dict_x = {"input_ids": tok_x, "attention_mask": torch.ones_like(tok_x)}
    reprs_dict = sample_reprs(dict_x, [0])
    assert len(reprs_dict) == 1
    assert isinstance(reprs_dict[0], list)

    multi_x = {"pixel_values": img_x, "input_ids": tok_x, "attention_mask": torch.ones_like(tok_x)}
    reprs_multi = sample_reprs(multi_x, [0])
    assert reprs_multi[0]["kind"] == "multimodal"
    assert "image" in reprs_multi[0] and len(reprs_multi[0]["tokens"]) == 20


def test_zero_code_cli_runs_unmodified_script(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "train.py"
    script.write_text(textwrap.dedent("""
        import torch
        from torch import nn
        model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        for _ in range(2):
            optimizer.zero_grad()
            model(torch.randn(3, 4)).square().mean().backward()
            optimizer.step()
    """), encoding="utf-8")
    assert main(["run", "--no-browser", "--every", "1", str(script)]) == 0
    runs = sorted((tmp_path / ".neuralmap" / "runs").iterdir())
    assert len(runs) == 1
    assert [f["step"] for f in RunReader(runs[0]).get_frames()] == [0, 1]
