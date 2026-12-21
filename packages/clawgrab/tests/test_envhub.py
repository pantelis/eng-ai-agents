"""Tests of the EnvHub folder: make_env, sim_settings, and loading it through lerobot 0.7.1."""

import importlib.util
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from clawgrab.evalsets import eval_set
from clawgrab.gym_env import ClawGrabGym, instruction
from clawgrab.layout import layout_id

ENVHUB = Path(__file__).resolve().parents[1] / "envhub"


def load_env_module():
    """Import envhub/env.py by path, as lerobot does.

    Args:
        None.

    Returns:
        the module.
    """
    spec = importlib.util.spec_from_file_location("clawgrab_envhub_test", ENVHUB / "env.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_make_env_shape():
    """make_env(n_envs=4) returns {"clawgrab": {"reference", "random"}} of unwrapped SyncVectorEnvs."""
    envs = load_env_module().make_env(n_envs=4)
    assert list(envs) == ["clawgrab"]
    assert list(envs["clawgrab"]) == ["reference", "random"]
    for vec in envs["clawgrab"].values():
        assert type(vec) is gym.vector.SyncVectorEnv
        assert vec.num_envs == 4 and len(vec.env_fns) == 4
        assert all(isinstance(e, ClawGrabGym) and e.sim is None for e in vec.envs)
        vec.close()


def test_make_env_start_kwarg():
    """start= keeps one task, split= sets the split that seeds select."""
    envs = load_env_module().make_env(n_envs=1, split="validation", start="random")
    assert list(envs["clawgrab"]) == ["random"]
    env = envs["clawgrab"]["random"].envs[0]
    assert (env.split, env.start) == ("validation", "random")


def test_train_split_resets_without_a_seed():
    """split="train" is offered, and a vector reset without a seed runs train indices 0, 1, 2 in turn.

    lerobot 0.7.1 rollout sessions reset with seed=None, so they need a split that allows it; test and
    validation still refuse such a reset.
    """
    envs = load_env_module().make_env(n_envs=1, split="train", start="reference")
    vec = envs["clawgrab"]["reference"]
    assert vec.get_attr("split") == ("train",)
    indices = [int(vec.reset()[1]["index"][0]) for _ in range(3)]
    assert indices == [0, 1, 2]
    vec.close()
    with pytest.raises(ValueError):
        load_env_module().make_env(n_envs=1, split="test")["clawgrab"]["reference"].reset()


def test_vector_env_episodes_follow_eval_set():
    """Seeds 0..3 of the vector envs are the first four layouts of the test set, per start."""
    envs = load_env_module().make_env(n_envs=4)
    specs = eval_set("test", 4)
    for task, half in (("reference", specs[:4]), ("random", specs[4:])):
        vec = envs["clawgrab"][task]
        obs, info = vec.reset(seed=0)
        assert list(info["layout_id"]) == [layout_id(s) for s in half]
        assert obs["pixels"].shape == (4, 64, 64, 3)
        assert list(vec.get_attr("task_description")) == [instruction(s) for s in half]
        vec.close()


def test_sim_settings_accepted_by_lerobot():
    """sim_settings has only keys lerobot 0.7.1 knows and builds a valid SimConfig."""
    from lerobot.sim.config import SimConfig
    from lerobot.sim.integrations import envhub

    settings = envhub.sim_settings("reference", str(ENVHUB), trust_remote_code=True)
    assert settings["fps"] == 10 and settings["control_mode"] == "delta"
    assert settings["features"]["observation.image"] == (64, 64, 3)
    assert settings["features"]["action"] == (3,)
    SimConfig(type="envhub", task="", **{k: v for k, v in settings.items()})


def test_lerobot_make_env_from_local_folder():
    """lerobot's make_env loads the local folder; seeds 0..3 give the eval set's episodes and instructions."""
    from lerobot.envs import make_env
    from lerobot.envs.configs import HubEnvConfig

    cfg = HubEnvConfig(hub_path=str(ENVHUB), trust_remote_code=True, make_env_kwargs={"start": "reference"})
    envs = make_env(cfg, n_envs=4)
    assert list(envs) == ["clawgrab"] and list(envs["clawgrab"]) == ["reference"]
    vec = envs["clawgrab"]["reference"]
    assert vec.descriptor.max_episode_steps > 0
    obs, info = vec.reset(seed=0)
    specs = eval_set("test", 4)[:4]
    assert set(obs) == {"observation.image", "observation.state"}
    assert obs["observation.image"].dtype == np.uint8 and obs["observation.image"].shape == (4, 64, 64, 3)
    squares = obs["observation.state"][:, [4, 6, 8]]
    assert np.allclose(squares, [s.square_x for s in specs], atol=1e-6)
    assert list(info["task"]) == [instruction(s) for s in specs]
    assert vec.call("_max_episode_steps")[0] == 60
    _, _, terminated, truncated, info = vec.step(np.zeros((4, 3), np.float32))
    assert not terminated.any() and not truncated.any()
    vec.close()


def test_trust_remote_code_required():
    """Without trust_remote_code lerobot refuses to run the folder's env.py."""
    from lerobot.envs import make_env
    from lerobot.envs.configs import HubEnvConfig

    with pytest.raises(RuntimeError, match="trust_remote_code"):
        make_env(HubEnvConfig(hub_path=str(ENVHUB)), n_envs=1)


def _expert_module(vec):
    """The scripted expert with bins as a torch module that lerobot's rollout accepts.

    The module reads each env's simulator through the vector env, so its actions are exactly
    those of a direct ClawGrab run. It also keeps the "task" strings lerobot passed it.

    Args:
        vec: the LocalVectorEnv lerobot built from the EnvHub folder.

    Returns:
        a PreTrainedPolicy with reset() and select_action(batch); lerobot's loop requires that type.
    """
    from dataclasses import dataclass

    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.pretrained import PreTrainedPolicy

    from clawgrab.expert import expert_action, from_tokens, to_tokens

    @dataclass
    class ExpertConfig(PreTrainedConfig):
        """Config of the test expert: no features to learn, nothing to optimize."""

        observation_delta_indices = None
        action_delta_indices = None
        reward_delta_indices = None

        def get_optimizer_preset(self):
            """No optimizer.

            Args:
                None.

            Returns:
                None.
            """
            return None

        def get_scheduler_preset(self):
            """No scheduler.

            Args:
                None.

            Returns:
                None.
            """
            return None

        def validate_features(self):
            """Nothing to validate.

            Args:
                None.

            Returns:
                None.
            """

    class Expert(PreTrainedPolicy):
        """Scripted expert over the sub-envs of vec."""

        config_class = ExpertConfig
        name = "clawgrab_test_expert"

        def __init__(self):
            """Set up the record of tasks seen.

            Args:
                None.

            Returns:
                None.
            """
            super().__init__(ExpertConfig(device="cpu"))
            self.tasks = []

        def get_optim_params(self):
            """No parameters.

            Args:
                None.

            Returns:
                an empty list.
            """
            return []

        def forward(self, batch):
            """Not trained.

            Args:
                batch: unused.

            Returns:
                never; raises NotImplementedError.
            """
            raise NotImplementedError

        def predict_action_chunk(self, batch, **kwargs):
            """One action per env, as a chunk of one.

            Args:
                batch: as in select_action.
                **kwargs: unused.

            Returns:
                float32 tensor (n_envs, 1, 3).
            """
            return self.select_action(batch)[:, None]

        def reset(self):
            """Start a batch of episodes: remember the next task strings.

            Args:
                None.

            Returns:
                None.
            """
            self.fresh = True

        def select_action(self, batch, **kwargs):
            """One action per env, from its own simulator.

            Args:
                batch: lerobot's observation batch; batch["task"] is the list of instructions.
                **kwargs: unused.

            Returns:
                float32 tensor (n_envs, 3).
            """
            if self.fresh:
                self.tasks.extend(batch["task"])
                self.fresh = False
            rows = [from_tokens(to_tokens(expert_action(env.sim)))[0] for env in vec._envs]
            return torch.from_numpy(np.stack(rows))

    return Expert()


def test_lerobot_eval_on_local_folder_matches_clawgrab():
    """lerobot-eval's evaluation loop on the local folder: 10 test episodes, reference start, scripted expert.

    The per-episode success and seeds must match a direct ClawGrab run, the metrics must carry
    the episode lengths, and the policy must receive each episode's own instruction.
    """
    from lerobot.envs import make_env
    from lerobot.envs.configs import HubEnvConfig
    from lerobot.processor.factory import make_policy_processor_pipelines
    from lerobot.processor import PolicyProcessorPipeline
    from lerobot.scripts.lerobot_eval import eval_policy_all

    from clawgrab.constants import T_MAX
    from clawgrab.env import ClawGrab
    from clawgrab.expert import expert_action, from_tokens, to_tokens

    n = 10
    specs = eval_set("test", n)[:n]
    sim = ClawGrab(specs, device="cpu")
    for _ in range(T_MAX + 1):
        if sim.done.all():
            break
        sim.step(from_tokens(to_tokens(expert_action(sim))))

    cfg = HubEnvConfig(hub_path=str(ENVHUB), trust_remote_code=True, make_env_kwargs={"start": "reference"})
    envs = make_env(cfg, n_envs=5)
    vec = envs["clawgrab"]["reference"]
    policy = _expert_module(vec)
    pre, post = make_policy_processor_pipelines([], [])
    identity = PolicyProcessorPipeline(steps=[])
    info = eval_policy_all(envs, policy, identity, PolicyProcessorPipeline(steps=[]), pre, post,
                           n_episodes=n, start_seed=0)
    (task,) = info["per_task"]
    episodes = task["metrics"]["per_episode"]
    assert [ep["seed"] for ep in episodes] == list(range(n))
    assert [ep["success"] for ep in episodes] == list(sim.end_reason == "delivered")
    from clawgrab.env import END_REASONS

    expected = [{"index": float(i), "length": float(sim.t[i]), "misses": float(sim.misses[i]),
                 "slips": float(sim.slips[i]), "drops": float(sim.drops[i]), "wrong": float(sim.wrong[i]),
                 "ever_closed": float(sim.first_close[i] >= 0), "first_close_step": float(sim.first_close[i]),
                 "holding_at_end": float(sim.held[i] >= 0), "delivered": float(sim.end_reason[i] == "delivered"),
                 "end_reason_code": float(END_REASONS.index(sim.end_reason[i]))} for i in range(n)]
    assert [ep["metrics"] for ep in episodes] == expected
    assert policy.tasks == [instruction(s) for s in specs]
    assert 0 < info["overall"]["n_success"] < n


def test_envhub_reference_scores_agree_with_package():
    """envhub/reference_scores.json holds the package's test scores per task id; validation is null."""
    import json

    from clawgrab.scores import load_scores

    hub = json.loads((ENVHUB / "reference_scores.json").read_text())
    pkg = load_scores()
    assert hub["n"] == pkg["n"] == 500 and pkg["split"] == "test"
    for task, start in (("reference", "reference_start"), ("random", "random_start")):
        assert hub[task]["validation"] is None
        assert set(hub[task]["test"]) == set(pkg[start])
        for policy, cell in pkg[start].items():
            for key in ("delivered_rate", "mean_return", "n", "rate_ci95"):
                assert hub[task]["test"][policy][key] == cell[key], (task, policy, key)
    assert hub["reference"]["test"]["expert_bins"]["delivered_rate"] == 0.704


@pytest.mark.parametrize("kwargs", [{"split": "dev"}, {"start": "reference_start"}])
def test_make_env_rejects_bad_options(kwargs):
    """make_env raises ValueError for a split or start it does not offer."""
    with pytest.raises(ValueError):
        load_env_module().make_env(n_envs=1, **kwargs)


def test_env_py_has_no_vendoring_fallback():
    """env.py imports the installed package and does not edit sys.path."""
    text = (ENVHUB / "env.py").read_text()
    assert "sys.path" not in text and "copy of the package" not in text
