"""Reports add up, repeat, and show a change without naming it."""

import json
from dataclasses import asdict

import pytest

from eng_ai_agents.specialists.clawgrab.machine import USUAL, Settings
from eng_ai_agents.specialists.clawgrab.pico_d import PicoD, PicoVLAD
from eng_ai_agents.specialists.clawgrab.run import run
from eng_ai_agents.specialists.report import wilson


def pico():
    return PicoD(PicoVLAD(d=16, layers=1, heads=2))


@pytest.fixture(scope="module")
def usual():
    return run(None, USUAL, episodes=60, seed=1, device="cpu")


def test_failures_add_up(usual):
    other = run(pico(), Settings(position=(1, 1)), episodes=12, seed=1, device="cpu")
    for r in (usual, other):
        assert r.delivered + sum(r.failures.values()) == r.episodes
        assert r.low <= r.rate <= r.high
        assert set(r.failures) == {"never_gripped", "dropped", "wrong_square", "out_of_time"}
    assert 0.5 < usual.rate < 0.9
    assert 60 * 30 < usual.sim_steps <= 60 * 60


def test_zero_episodes_is_an_error():
    with pytest.raises(ValueError, match="episodes"):
        run(None, USUAL, episodes=0, seed=1)


def test_same_seed_same_report(usual):
    assert run(None, USUAL, episodes=60, seed=1, device="cpu") == usual


@pytest.mark.parametrize(
    ("change", "name", "sign"),
    [
        ({"light": (-1, -1)}, "brightness", -1),
        ({"size": (1, 1)}, "square_width_px", 1),
        ({"dynamics": (1, 1)}, "move_per_command", -1),
        ({"position": (1, 1)}, "start_spread", 1),
    ],
)
def test_measurements_show_the_change(usual, change, name, sign):
    r = run(None, Settings(**change), episodes=60, seed=1, device="cpu")
    assert sign * (r.measurements[name] - usual.measurements[name]) > 0.05
    others = set(usual.measurements) - {name, "start_x", "start_z"}
    for other in others:
        assert r.measurements[other] == pytest.approx(usual.measurements[other], rel=0.06, abs=0.03), other


def test_usual_measurements(usual):
    m = usual.measurements
    assert m["brightness"] == pytest.approx(0.86, abs=0.01)
    assert m["square_width_px"] == pytest.approx(5.12, abs=0.3)
    assert m["move_per_command"] == pytest.approx(1.0, abs=0.01)
    assert (m["start_x"], m["start_z"], m["start_spread"]) == pytest.approx((0.07, 0.9, 0.0), abs=1e-3)


def test_hidden_settings_are_not_in_the_log(tmp_path):
    secret = Settings(light=(-0.73, -0.73))
    run(None, secret, episodes=4, seed=1, log=tmp_path / "a.jsonl", hide_settings=True, device="cpu")
    run(None, secret, episodes=4, seed=1, log=tmp_path / "b.jsonl", device="cpu")
    hidden, shown = (tmp_path / "a.jsonl").read_text(), (tmp_path / "b.jsonl").read_text()
    for name in ("settings", *asdict(secret)):
        assert f'"{name}"' not in hidden
    assert json.loads(shown.splitlines()[0])["settings"]["light"] == [-0.73, -0.73]
    lines = [json.loads(x) for x in hidden.splitlines()]
    assert [lines[0]["event"], lines[1]["event"], lines[-1]["event"]] == ["run", "step", "report"]


def test_wilson():
    low, high = wilson(330, 500)
    assert (low, high) == pytest.approx((0.6173, 0.7002), abs=1e-3)
    assert wilson(0, 10)[0] == 0
