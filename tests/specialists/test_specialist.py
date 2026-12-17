"""Specialists refuse what they were not trained for, survive a round trip to disk, and run alone."""

import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from eng_ai_agents.specialists.base import load, save
from eng_ai_agents.specialists.card import Card
from eng_ai_agents.specialists.clawgrab.machine import ClawGrab
from eng_ai_agents.specialists.clawgrab.pico_c import PicoC, PicoVLAC
from eng_ai_agents.specialists.clawgrab.pico_d import PicoD, PicoVLAD
from eng_ai_agents.specialists.context import Context, UnsupportedContext


ON = np.ones(6, bool)
SMALL = {"d": 16, "layers": 1, "heads": 2}


def pico_d(**kwargs):
    torch.manual_seed(0)
    return PicoD(PicoVLAD(**SMALL), **kwargs)


def pico_c(**kwargs):
    torch.manual_seed(0)
    return PicoC(PicoVLAC(**SMALL, d_act=16, act_layers=1, act_heads=2), **kwargs)


@pytest.fixture(scope="module")
def seen():
    return ClawGrab(6, seed=3, device="cpu").observe()


@pytest.mark.parametrize("make", [pico_d, pico_c])
def test_unsupported_field_is_refused(make, seen):
    with pytest.raises(UnsupportedContext, match="mistake"):
        make().act(seen[0], Context(task=seen[1], mistake=False), ON)


@pytest.mark.parametrize("make", [pico_d, lambda: pico_d(greedy=False), pico_c, lambda: pico_c(execute=2)])
def test_save_load_same_actions(make, seen, tmp_path):
    one = make()
    save(one, tmp_path / "s")
    two = load(tmp_path / "s", device="cpu")
    assert two.card == one.card
    context = Context(task=seen[1])
    for s in (one, two):
        s.start(seed=4)
    for _ in range(3):
        np.testing.assert_array_equal(one.act(seen[0], context, ON), two.act(seen[0], context, ON))
    assert all(t.device.type == "cpu" for t in load_file(tmp_path / "s" / "model.safetensors").values())


def test_start_clears_chunks(seen):
    s, context = pico_c(execute=8), Context(task=seen[1])
    s.start()
    s.act(seen[0], context, ON)
    s.act(seen[0], context, ON)
    assert s.queries == 6
    s.start()
    s.act(seen[0], context, ON)
    assert s.queries == 6


@pytest.mark.parametrize("make", [pico_d, pico_c])
def test_finished_environments_get_zero(make, seen):
    alive = np.arange(6) < 3
    a = make().act(seen[0], Context(task=seen[1]), alive)
    assert a.shape == (6, 3)
    assert a.dtype == np.float32
    assert (a[3:] == 0).all()
    assert (a[:3] != 0).any()


def test_published_parameter_counts():
    assert sum(p.numel() for p in PicoVLAD().parameters()) == 907_661
    assert sum(p.numel() for p in PicoVLAC().parameters()) == 1_048_355


def test_card_round_trip():
    card = Card(name="x", version="1", parent="0", working_range={"usual": {"rate": 0.66, "episodes": 500}})
    assert Card.from_json(card.to_json()) == card


def test_no_agent_framework_needed():
    code = """
import sys
for name in ("pydantic_ai", "harbor", "openai", "anthropic", "httpx", "huggingface_hub", "ray"):
    sys.modules[name] = None
import numpy as np, torch
from eng_ai_agents.specialists.context import Context
from eng_ai_agents.specialists.clawgrab.machine import ClawGrab
from eng_ai_agents.specialists.clawgrab.pico_d import PicoD, PicoVLAD
img, text = ClawGrab(2, device="cpu").observe()
print(PicoD(PicoVLAD(d=16, layers=1, heads=2)).act(img, Context(task=text), np.ones(2, bool)).shape)
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert "(2, 3)" in out.stdout, out.stderr[-800:]


def test_package_source_names_no_framework():
    root = pathlib.Path(sys.modules[Card.__module__].__file__).parent
    for path in root.rglob("*.py"):
        text = path.read_text()
        assert "pydantic_ai" not in text
        assert "import harbor" not in text


def with_label(**kwargs):
    torch.manual_seed(0)
    return PicoD(PicoVLAD(**SMALL, fields=("mistake",)), **kwargs)


def test_published_weights_still_load():
    assert set(PicoVLAD(**SMALL).state_dict()) < set(PicoVLAD(**SMALL, fields=("mistake",)).state_dict())
    assert PicoVLAD().config["fields"] == []


def test_new_label_changes_nothing_at_first(seen):
    plain, labeled = pico_d(), with_label()
    labeled.model.load_state_dict(plain.model.state_dict(), strict=False)
    assert labeled.card.context_fields == ["mistake"]
    expected = plain.act(seen[0], Context(task=seen[1]), ON)
    for label in (None, False, True):
        np.testing.assert_array_equal(labeled.act(seen[0], Context(task=seen[1], mistake=label), ON), expected)


def test_label_reaches_the_network(seen):
    s = with_label()
    torch.nn.init.normal_(s.model.label.weight)
    h = [
        s.model.context(torch.as_tensor(seen[0]) / 255, torch.as_tensor(seen[1]), torch.full((6,), k))
        for k in range(3)
    ]
    assert not torch.allclose(h[0], h[1])
    assert not torch.allclose(h[1], h[2])


def test_labeled_specialist_round_trip(tmp_path):
    save(with_label(), tmp_path / "s")
    assert load(tmp_path / "s", device="cpu").card.context_fields == ["mistake"]


def test_unknown_field_is_refused():
    with pytest.raises(ValueError, match="speed"):
        PicoVLAD(**SMALL, fields=("speed",))
