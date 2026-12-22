"""The LeRobot policies against the specialists of the course package, and through LeRobot's own loaders."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from clawgrab import constants
from clawgrab.expert import from_tokens, to_tokens
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.constants import OBS_IMAGE
from lerobot.utils.import_utils import register_third_party_plugins
from safetensors.torch import save_file

from lerobot_policy_picovla import PicoVLACConfig, PicoVLADConfig
from lerobot_policy_picovla.convert import convert
from lerobot_policy_picovla.modeling_picovla_c import PicoVLACPolicy
from lerobot_policy_picovla.modeling_picovla_d import PicoVLADPolicy


REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))  # eng_ai_agents, without installing the course package

from eng_ai_agents.specialists.clawgrab import pico_c, pico_d, recipes  # noqa: E402
from eng_ai_agents.specialists.context import Context  # noqa: E402


N = 6
TASKS = [t.format(c) for t in constants.TEMPLATES for c in constants.COLOR_NAMES][:N]
TEXT = np.array([constants.tokenize(c, t) for t in range(3) for c in range(3)])[:N]


@pytest.fixture
def images():
    """N random uint8 images in the layout of the specialists."""
    return np.random.default_rng(0).integers(0, 256, (N, 3, 64, 64), dtype=np.uint8)


def batch(images):
    """The batch LeRobot gives a policy for these images."""
    return {OBS_IMAGE: torch.from_numpy(images).float() / 255, "task": list(TASKS)}


def book_checkpoint(folder, model, extra=None):
    """Write a network in the format of the checkpoints that the book pages publish."""
    folder.mkdir()
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, folder / "model.safetensors")
    config = {k: v for k, v in model.config.items() if k != "fields"}
    (folder / "config.json").write_text(json.dumps({**config, **(extra or {})}))
    return folder


def load(folder):
    """Load a checkpoint as lerobot-eval does: type from the configuration, then policy and processors."""
    config = PreTrainedConfig.from_pretrained(folder, trust_remote_code=False)
    policy = get_policy_class(config.type).from_pretrained(folder, config=config)
    return policy, *make_pre_post_processors(config, pretrained_path=folder)


def test_vocabulary_is_clawgrabs():
    config = PicoVLADConfig(device="cpu")
    assert config.vocabulary == list(constants.VOCAB)
    assert (config.text_length, config.image_size) == (constants.L_TEXT, constants.IMG)
    assert (config.max_step, config.n_bins) == (constants.MAX_STEP, constants.N_BINS)
    assert PicoVLADPolicy(config).tokenize(TASKS).tolist() == TEXT.tolist()


def test_d_gives_the_specialists_actions(tmp_path, images):
    torch.manual_seed(0)
    model = pico_d.PicoVLAD(use_film=False)
    convert(book_checkpoint(tmp_path / "book", model, {"n_bins": 21}), tmp_path / "lerobot", device="cpu")
    policy, pre, post = load(tmp_path / "lerobot")
    assert not policy.config.use_film
    expected = pico_d.PicoD(model).act(images, Context(task=TEXT), np.ones(N, bool))
    got = post(policy.select_action(pre(batch(images)))).numpy()
    assert got.dtype == np.float32 and np.array_equal(got, expected)


def test_c_gives_the_specialists_actions_over_two_chunks(tmp_path):
    torch.manual_seed(0)
    model = pico_c.PicoVLAC()
    convert(book_checkpoint(tmp_path / "book", model), tmp_path / "lerobot", device="cpu", n_action_steps=3)
    policy, pre, post = load(tmp_path / "lerobot")
    specialist = pico_c.PicoC(model, execute=3)
    specialist.start(7)
    torch.manual_seed(7)  # both draw the noise from a CPU generator with this seed
    policy.reset()
    rng = np.random.default_rng(1)
    for _ in range(6):
        images = rng.integers(0, 256, (N, 3, 64, 64), dtype=np.uint8)
        expected = specialist.act(images, Context(task=TEXT), np.ones(N, bool))
        got = post(policy.select_action(pre(batch(images)))).numpy()
        np.testing.assert_allclose(got, expected, atol=1e-7)
    assert specialist.queries == 2 * N


def test_reset_drops_the_chunk(images):
    policy = PicoVLACPolicy(PicoVLACConfig(device="cpu")).eval()
    policy.select_action(batch(images))
    assert policy.count_queued_actions() == 3
    policy.reset()
    assert policy.count_queued_actions() == 0


def test_bins_match_clawgrab():
    policy = PicoVLADPolicy(PicoVLADConfig(device="cpu"))
    actions = np.random.default_rng(0).uniform([-0.06, -0.06, 0], [0.06, 0.06, 1], (500, 3)).astype(np.float32)
    tokens = to_tokens(actions)
    assert np.array_equal(policy.to_tokens(torch.from_numpy(actions)).numpy(), tokens)
    centers = from_tokens(tokens)
    assert np.array_equal(policy.centers[torch.from_numpy(tokens[:, :2])].numpy(), centers[:, :2])


def test_d_loss_is_the_recipes(images):
    policy = PicoVLADPolicy(PicoVLADConfig(device="cpu"))
    model = pico_d.PicoVLAD()
    model.load_state_dict(policy.model.state_dict())
    z = np.random.default_rng(2).integers(0, [21, 21, 2], (N, 3))
    b = batch(images)
    loss, _ = policy({**b, "action": torch.from_numpy(from_tokens(z))})
    expected = recipes._bc_loss(model, (b[OBS_IMAGE], torch.from_numpy(TEXT), torch.from_numpy(z), None))
    assert loss.item() == pytest.approx(expected.item(), abs=1e-5)


def test_c_loss_is_the_recipes_at_the_end_of_an_episode(images):
    policy = PicoVLACPolicy(PicoVLACConfig(device="cpu"))
    model = pico_c.PicoVLAC()
    model.load_state_dict(policy.model.state_dict())
    z = np.random.default_rng(3).integers(0, [21, 21, 2], (N, 3))
    t = np.arange(N)
    data = recipes.Demos(images, TEXT, z, np.zeros(N, int), t, np.ones(N, bool), np.zeros(N, bool), N)
    chunk = torch.from_numpy(recipes.chunks(data, 8))
    want = t[:, None] + np.arange(8)  # LeRobot repeats the last action past the end and marks it as padding
    action = torch.from_numpy(from_tokens(z)[np.minimum(want, N - 1)])
    b = batch(images)
    torch.manual_seed(5)
    loss, _ = policy({**b, "action": action, "action_is_pad": torch.from_numpy(want >= N)})
    torch.manual_seed(5)
    expected = model.loss(b[OBS_IMAGE], torch.from_numpy(TEXT), chunk)
    assert loss.item() == pytest.approx(expected.item(), abs=1e-5)


@pytest.mark.parametrize("sentence", ["", "grab the yellow square", "grab the red square now please", "<pad>"])
def test_unreadable_instruction_is_refused(sentence):
    with pytest.raises(ValueError, match="cannot read the instruction"):
        PicoVLADPolicy(PicoVLADConfig(device="cpu")).tokenize([sentence])


def test_checkpoint_with_other_weights_is_refused(tmp_path):
    convert(book_checkpoint(tmp_path / "book", pico_d.PicoVLAD()), tmp_path / "out", device="cpu")
    weights = tmp_path / "out" / "model.safetensors"
    save_file({"other": torch.zeros(1)}, weights)
    with pytest.raises(RuntimeError):
        load(tmp_path / "out")


def test_checkpoint_with_unknown_settings_is_refused(tmp_path):
    source = book_checkpoint(tmp_path / "book", pico_d.PicoVLAD(), {"fourier": True})
    with pytest.raises(ValueError, match="fourier"):
        convert(source, tmp_path / "out")


def test_lerobot_finds_the_plugin_in_a_new_process():
    assert importlib.util.find_spec("lerobot_policy_picovla")
    code = (
        "from lerobot.utils.import_utils import register_third_party_plugins as r; r();"
        "from lerobot.configs.policies import PreTrainedConfig as P;"
        "assert {'picovla_c', 'picovla_d'} <= set(P.get_known_choices())"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    register_third_party_plugins()  # a second registration in one process does no harm


@pytest.mark.parametrize("config", [PicoVLACConfig, PicoVLADConfig])
def test_an_image_size_the_network_cannot_read_is_refused(config):
    with pytest.raises(ValueError, match="image_size=128"):
        config(image_size=128, device="cpu")
