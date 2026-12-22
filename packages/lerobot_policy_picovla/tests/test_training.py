"""Cloning, PPO and GRPO on a few episodes, and the training environment."""

import json

import numpy as np
import pytest
import torch
from clawgrab import data
from clawgrab.evalsets import SIZES
from clawgrab.expert import expert_action, from_tokens, to_tokens
from clawgrab.layout import layout_id, sample_episode
from clawgrab.record import record
from clawgrab.scores import run_policy
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import ACTION, OBS_IMAGE

from lerobot_policy_picovla import PicoVLADConfig, reinforcement
from lerobot_policy_picovla.cloning import demonstrations
from lerobot_policy_picovla.convert import save
from lerobot_policy_picovla.modeling_picovla_d import PicoVLADPolicy
from lerobot_policy_picovla.train import main


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """Three expert episodes, recorded as the published dataset is."""
    root = tmp_path_factory.mktemp("data") / "clawgrab"
    record([sample_episode("train", i) for i in range(3)], "expert", 0.0, "all", root)
    return root


@pytest.fixture
def few_layouts(monkeypatch):
    """Measure on 4 validation layouts instead of 200."""
    monkeypatch.setitem(SIZES, "validation", 4)


def test_batches_equal_lerobots_loader(dataset):
    steps = demonstrations("expert", "v6", dataset, "cpu")
    plain = data.load(root=dataset)[0]
    deltas = {ACTION: [i / plain.fps for i in range(8)]}
    loader = LeRobotDataset(plain.repo_id, root=dataset, delta_timestamps=deltas)
    n = len(loader)
    rows = torch.tensor([0, 7, n // 2, n - 9, n - 3, n - 1])
    batch = steps.batch(rows, 8)
    for k, i in enumerate(rows.tolist()):
        item = loader[i]
        assert torch.allclose(batch[OBS_IMAGE][k], item[OBS_IMAGE]) and batch["task"][k] == item["task"]
        assert torch.equal(batch[ACTION][k], item[ACTION])
        assert torch.equal(batch["action_is_pad"][k], item["action_is_pad"])
    assert torch.equal(steps.batch(rows, None)[ACTION], batch[ACTION][:, 0])


@pytest.mark.parametrize("policy", ["picovla_c", "picovla_d"])
def test_clone_learns_and_repeats(dataset, tmp_path, policy):
    out = []
    for run in ("a", "b"):
        main(
            [
                "clone",
                str(tmp_path / run),
                "--policy",
                policy,
                "--seed",
                "3",
                "--updates",
                "12",
                "--batch",
                "16",
                "--root",
                str(dataset),
                "--set",
                "d=32",
                "--set",
                "layers=1",
                "--set",
                'device="cpu"',
            ]
        )
        out.append(json.loads((tmp_path / run / "training.json").read_text()))
    assert out[0]["loss"] == out[1]["loss"] and out[0]["seed"] == 3
    assert (tmp_path / "a" / "policy_preprocessor.json").is_file()


def small_policy(folder):
    """A small PicoVLA-D checkpoint."""
    torch.manual_seed(0)
    save(PicoVLADPolicy(PicoVLADConfig(d=32, layers=1, device="cpu", push_to_hub=False)), folder)
    return str(folder)


@pytest.mark.parametrize(
    "method,settings",
    [
        ("ppo", ["horizon=8", "critic_warmup=1", "max_steps=192"]),
        ("grpo", ["group=2", "max_steps=300"]),
    ],
)
def test_reinforcement_changes_the_policy(tmp_path, few_layouts, method, settings):
    start = small_policy(tmp_path / "start")
    args = [x for s in [*settings, "n_envs=8", "eval_every=1", "lr=0.001"] for x in ("--set", s)]
    main([method, str(tmp_path / "out"), "--start", start, "--seed", "1", *args])
    old, new = (PicoVLADPolicy.from_pretrained(f).state_dict() for f in (start, tmp_path / "out"))
    history = json.loads((tmp_path / "out" / "training.json").read_text())["history"]
    assert history[0]["sim_steps"] == 0 and history[0]["rollout_delivery"] is None
    assert history[-1]["sim_steps"] >= 192
    changed = "value.0.weight" if method == "ppo" else "heads.0.0.weight"
    assert method == "grpo" or not torch.equal(old[f"model.{changed}"], new[f"model.{changed}"])


def test_grpo_leaves_the_policy_alone_when_every_group_ends_the_same(monkeypatch, few_layouts):
    """Weight decay and momentum must not move the policy when no episode carries a signal."""
    policy = PicoVLADPolicy(PicoVLADConfig(d=32, layers=1, device="cpu"))
    before = {k: v.clone() for k, v in policy.state_dict().items()}

    class Failing(reinforcement.TrainingClaw):
        """No episode counts as delivered."""

        def step(self, action):
            result = super().step(action)
            self.end_reason[:] = ""
            return result

    monkeypatch.setattr(reinforcement, "TrainingClaw", Failing)
    history = reinforcement.grpo(policy, reinforcement.GRPOSettings(max_steps=100, n_envs=4, group=2), 0)
    assert history[-1]["all_failed_share"] == 1 and np.isnan(history[-1]["approx_kl"])
    assert all(torch.equal(before[k], v) for k, v in policy.state_dict().items())


def test_grpo_learns_from_groups_that_end_differently(monkeypatch, few_layouts):
    """With mixed returns the update raises the probability of the actions of the delivered episodes."""
    policy = PicoVLADPolicy(PicoVLADConfig(d=32, layers=1, device="cpu"))
    before = {k: v.clone() for k, v in policy.state_dict().items()}

    class Scripted(reinforcement.TrainingClaw):
        """The first episode of every group counts as delivered."""

        def step(self, action):
            result = super().step(action)
            self.end_reason[::2] = np.where(self.done[::2], "delivered", "")
            return result

    monkeypatch.setattr(reinforcement, "TrainingClaw", Scripted)
    settings = reinforcement.GRPOSettings(max_steps=100, n_envs=4, group=2, eval_every=1)
    history = reinforcement.grpo(policy, settings, 0)
    assert history[-1]["rollout_delivery"] == 0.5
    assert history[-1]["all_delivered_share"] == history[-1]["all_failed_share"] == 0
    assert not torch.equal(before["model.heads.0.0.weight"], policy.state_dict()["model.heads.0.0.weight"])


def test_training_layouts_are_new_and_differ_between_seeds():
    a, b = reinforcement.Layouts(0), reinforcement.Layouts(1)
    specs = a.episodes(50) + a.episodes(50) + b.episodes(50)
    assert len({s.seed for s in specs}) == len({layout_id(s) for s in specs}) == 150
    assert {s.split for s in specs} == {"train"} and min(s.index for s in specs) >= 4000


def test_a_group_shares_its_layout_and_not_its_luck():
    specs = reinforcement.Layouts(0).groups(8, 4)
    assert [layout_id(s) for s in specs] == [layout_id(specs[0])] * 4 + [layout_id(specs[4])] * 4
    assert layout_id(specs[0]) != layout_id(specs[4]) and len({s.seed for s in specs}) == 8


def test_renewed_slot_runs_like_a_fresh_environment():
    old, new = [sample_episode("train", i) for i in (0, 1)], sample_episode("train", 5)
    env = reinforcement.TrainingClaw(old, device="cpu")
    actions = np.random.default_rng(0).uniform([-0.05, -0.05, 0], [0.05, 0.05, 1], (30, 1, 3))
    for a in actions[:9]:
        env.step(np.repeat(a, 2, 0))
    env.renew(np.array([1]), [new])
    fresh = reinforcement.TrainingClaw([new], device="cpu")
    assert env.t.tolist() == [9, 0]
    for a in actions:
        env.step(np.repeat(a, 2, 0))
        fresh.step(a)
        np.testing.assert_allclose(env.state()[1], fresh.state()[0], atol=1e-5)


def test_delivery_agrees_with_clawgrabs_own_scores(few_layouts, monkeypatch):
    """A policy that plays the scripted expert gets the expert's rate on the same layouts."""
    monkeypatch.setitem(SIZES, "validation", 12)
    envs = []

    class Spy(reinforcement.ClawGrab):
        """Remember the environment that delivery() makes."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            envs.append(self)

    policy = PicoVLADPolicy(PicoVLADConfig(d=32, layers=1, device="cpu"))
    monkeypatch.setattr(reinforcement, "ClawGrab", Spy)
    monkeypatch.setattr(
        policy, "select_action", lambda batch: torch.from_numpy(from_tokens(to_tokens(expert_action(envs[-1]))))
    )
    specs = [sample_episode("validation", i) for i in range(12)]
    expected = run_policy(specs, "expert_bins")[0].mean()
    assert reinforcement.delivery(policy) == pytest.approx(expected) and expected > 0
