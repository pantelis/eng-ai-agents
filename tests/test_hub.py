import pathlib
import shutil
from types import SimpleNamespace

import pytest
import torch
from huggingface_hub import PyTorchModelHubMixin

from eng_ai_agents import hub


def test_mode_defaults_to_load(monkeypatch):
    monkeypatch.delenv("AEGEAN_TRAIN", raising=False)
    assert hub.artifact_mode() == "load"


def test_mode_train(monkeypatch):
    monkeypatch.setenv("AEGEAN_TRAIN", "1")
    assert hub.artifact_mode() == "train"


def test_config_mismatch_names_keys():
    with pytest.raises(hub.ConfigMismatch) as e:
        hub.check_config({"steps": 8000, "seed": 1}, {"steps": 4000, "seed": 1}, "aegean-ai/x")
    assert "steps" in str(e.value) and "seed" not in str(e.value)
    assert "AEGEAN_TRAIN=1" in str(e.value)


def test_config_extra_key_is_a_mismatch():
    with pytest.raises(hub.ConfigMismatch):
        hub.check_config({"steps": 8000}, {"steps": 8000, "lr": 5e-4}, "aegean-ai/x")


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """Replace the network calls with a temporary folder keyed by (repo_id, version)."""
    store = {}

    def download(repo_id, version, repo_type):
        src = store.get((repo_id, version))
        if src is None:
            return None
        dst = tmp_path / "dl" / repo_id.replace("/", "__") / version
        if not dst.exists():
            shutil.copytree(src, dst)
        return dst

    def publish(local_dir, repo_id, version, repo_type, *, private=False):
        if download.fail_publish:
            raise RuntimeError("upload failed")
        if (repo_id, version) in store:
            raise hub.TagExists(f"{repo_id} already has tag {version}")
        dst = tmp_path / "store" / repo_id.replace("/", "__") / version
        shutil.copytree(local_dir, dst)
        store[(repo_id, version)] = dst
        download.published.append((repo_id, version))

    def tag_exists(repo_id, version, repo_type):
        return (repo_id, version) in store

    def ensure_repo(repo_id, repo_type, *, private=False):
        if download.deny_repo:
            raise PermissionError("403")
        download.repos.append(repo_id)

    download.published = []
    download.store_dir = tmp_path / "store"
    download.repos = []
    download.fail_publish = False
    download.deny_repo = False
    monkeypatch.setattr(hub, "_download", download)
    monkeypatch.setattr(hub, "_publish", publish)
    monkeypatch.setattr(hub, "_tag_exists", tag_exists)
    monkeypatch.setattr(hub, "_ensure_repo", ensure_repo)
    return download


def test_uint8_roundtrip():
    img = torch.rand(3, 5, 8, 8)
    cols = hub.dataset_to_tensors(hub.tensors_to_dataset({"img": img, "z": torch.arange(3)}, ("img",)), ("img",))
    assert cols["img"].shape == img.shape and cols["img"].dtype == torch.float32
    assert (cols["img"] - img).abs().max() <= 1 / 255 + 1e-6
    assert torch.equal(cols["z"], torch.arange(3))


def test_dataset_train_publishes_then_load_reads(fake_hub, monkeypatch):
    monkeypatch.setenv("AEGEAN_TRAIN", "1")
    calls = []
    build = lambda: calls.append(1) or hub.tensors_to_dataset({"z": torch.arange(4)})
    hub.load_or_build_dataset("aegean-ai/d", "v1", build, {"n": 4})
    monkeypatch.delenv("AEGEAN_TRAIN")
    ds = hub.load_or_build_dataset("aegean-ai/d", "v1", build, {"n": 4})
    assert len(ds) == 4 and calls == [1] and fake_hub.published == [("aegean-ai/d", "v1")]


def test_dataset_load_missing_builds_without_publishing(fake_hub, monkeypatch):
    monkeypatch.delenv("AEGEAN_TRAIN", raising=False)
    ds = hub.load_or_build_dataset("aegean-ai/none", "v1", lambda: hub.tensors_to_dataset({"z": torch.arange(2)}), {})
    assert len(ds) == 2 and fake_hub.published == []


def _http_error(status):
    from huggingface_hub.utils import httpx
    from huggingface_hub.errors import HfHubHTTPError

    request = httpx.Request("GET", "https://huggingface.co/x")
    return HfHubHTTPError(f"HTTP {status}", response=httpx.Response(status, request=request))


@pytest.mark.parametrize("kind", ["repo", "revision"])
def test_download_missing_returns_none(monkeypatch, capsys, kind):
    from huggingface_hub.utils import httpx
    import huggingface_hub
    from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

    request = httpx.Request("GET", "https://huggingface.co/x")
    errors = {
        "repo": RepositoryNotFoundError("gone", response=httpx.Response(404, request=request)),
        "revision": RevisionNotFoundError("gone", response=httpx.Response(404, request=request)),
    }

    def boom(*args, **kwargs):
        raise errors[kind]

    monkeypatch.setattr(huggingface_hub, "snapshot_download", boom)
    assert hub._download("aegean-ai/x", "v1", "dataset") is None
    assert "not found" in capsys.readouterr().out


def _closed_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("network", ["offline", "closed-port"])
def test_real_download_without_network_returns_none(tmp_path, network):
    """Call the real snapshot_download in a fresh process, since huggingface_hub reads these variables at import."""
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if not k.startswith("HF_")}
    env["HF_HOME"] = str(tmp_path / "hf")
    if network == "offline":
        env["HF_HUB_OFFLINE"] = "1"
    else:
        env["HF_ENDPOINT"] = f"http://127.0.0.1:{_closed_port()}"
    code = "from eng_ai_agents import hub; print('RESULT', hub._download('aegean-ai/x', 'v1', 'dataset'))"
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "RESULT None" in r.stdout and "could not be reached" in r.stdout


@pytest.mark.parametrize("status", [401, 403, 429, 500])
def test_download_other_http_errors_propagate(monkeypatch, status):
    import huggingface_hub
    from huggingface_hub.errors import HfHubHTTPError

    def boom(*args, **kwargs):
        raise _http_error(status)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", boom)
    with pytest.raises(HfHubHTTPError):
        hub._download("aegean-ai/x", "v1", "dataset")


def _not_found(cls, status):
    from huggingface_hub.utils import httpx

    request = httpx.Request("GET", "https://huggingface.co/x")
    return cls("denied", response=httpx.Response(status, request=request))


def test_download_gated_repo_propagates(monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import GatedRepoError

    def boom(*args, **kwargs):
        raise _not_found(GatedRepoError, 403)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", boom)
    with pytest.raises(GatedRepoError):
        hub._download("aegean-ai/x", "v1", "model")


def test_download_401_with_a_token_propagates(monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import RepositoryNotFoundError

    def boom(*args, **kwargs):
        raise _not_found(RepositoryNotFoundError, 401)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", boom)
    monkeypatch.setattr(hub, "_has_token", lambda: True)
    with pytest.raises(RepositoryNotFoundError):
        hub._download("aegean-ai/x", "v1", "model")


def test_download_401_without_a_token_falls_back(monkeypatch, capsys):
    import huggingface_hub
    from huggingface_hub.errors import RepositoryNotFoundError

    def boom(*args, **kwargs):
        raise _not_found(RepositoryNotFoundError, 401)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", boom)
    monkeypatch.setattr(hub, "_has_token", lambda: False)
    assert hub._download("aegean-ai/x", "v1", "model") is None
    assert "private" in capsys.readouterr().out


class Tiny(torch.nn.Module, PyTorchModelHubMixin):
    def __init__(self, d: int = 4):
        super().__init__()
        self.lin = torch.nn.Linear(d, 1)


def test_model_roundtrip_keeps_weights_and_metrics(fake_hub, monkeypatch):
    monkeypatch.setenv("AEGEAN_TRAIN", "1")
    m0 = Tiny(4)
    hub.load_or_train_model("aegean-ai/m", "v1", Tiny, lambda: (m0, {"loss": 0.25, "hist": [[1, 0.5]]}), {"d": 4})
    monkeypatch.delenv("AEGEAN_TRAIN")
    m1, metrics = hub.load_or_train_model("aegean-ai/m", "v1", Tiny, lambda: pytest.fail("trained"), {"d": 4})
    assert torch.equal(m0.lin.weight, m1.lin.weight)
    assert metrics == {"loss": 0.25, "hist": [[1, 0.5]]} and isinstance(metrics["loss"], float)
    assert not m1.training


def test_model_card_summarizes_long_metrics(fake_hub, monkeypatch):
    monkeypatch.setenv("AEGEAN_TRAIN", "1")
    metrics = {"loss": 0.25, "history": [[i, 0.5, 0.6] for i in range(100)], "per_run": {"a": 1, "b": 2}}
    hub.load_or_train_model("aegean-ai/card", "v1", Tiny, lambda: (Tiny(), metrics), {})
    card = (fake_hub.store_dir / "aegean-ai__card" / "v1" / "README.md").read_text()
    assert "| loss | 0.25 |" in card
    assert "| history | list of 100 values |" in card
    assert "| per_run | dict of 2 entries |" in card
    assert "0.6" not in card


PAGE = "https://aegean.ai/aiml-common/lectures/vla/ppo-vla"


def test_model_card_links_page_and_lists_config(fake_hub, monkeypatch):
    monkeypatch.setenv("AEGEAN_TRAIN", "1")
    config = {"gamma": 0.99, "start": "aegean-ai/bc@v1", "history_fields": ["iteration", "delivery"]}
    hub.load_or_train_model(
        "aegean-ai/c", "v1", Tiny, lambda: (Tiny(), {"loss": 0.25}), config, card="A policy.", page=PAGE
    )
    card = (fake_hub.store_dir / "aegean-ai__c" / "v1" / "README.md").read_text()
    assert card.startswith("---\nlicense: apache-2.0\n---\n")
    assert "A policy." in card
    assert f"[{PAGE}]({PAGE})" in card
    assert "| gamma | 0.99 |" in card
    assert "| start | aegean-ai/bc@v1 |" in card
    assert "| history_fields | iteration, delivery |" in card
    assert "| loss | 0.25 |" in card


def test_model_card_tabulates_history_with_its_fields():
    metrics = {"history": [[0, float("nan")], [10, 0.63281], [20, 5.5e-08]]}
    card = hub.model_card("x", {"history_fields": ["iteration", "delivery"]}, metrics)
    assert "| iteration | delivery |" in card
    assert "| 0 | n/a |" in card
    assert "| 10 | 0.633 |" in card
    assert "| 20 | 5.5e-08 |" in card
    assert "list of" not in card


def test_model_card_history_fields_argument_names_columns():
    metrics = {"history": [[95779, 0.72, 0.464]]}
    card = hub.model_card("x", {}, metrics, history_fields=["samples", "chute", "random"])
    assert "| samples | chute | random |" in card
    assert "| 95779 | 0.72 | 0.464 |" in card


def test_model_card_rounds_scalar_metrics():
    card = hub.model_card("x", {}, {"loss": 1.2607122831808117, "seconds": 105.94694018363953})
    assert "| loss | 1.26 |" in card and "| seconds | 106 |" in card


def test_model_card_without_fields_summarizes_history():
    card = hub.model_card("x", {}, {"history": [[1, 2, 3]] * 4})
    assert "| history | list of 4 values |" in card


def test_dataset_card_links_page_and_lists_config(fake_hub, monkeypatch):
    import datasets

    monkeypatch.setenv("AEGEAN_TRAIN", "1")

    def build():
        return datasets.Dataset.from_dict({"a": [1, 2]})

    hub.load_or_build_dataset("aegean-ai/d", "v1", build, {"seed": 1}, card="Demos.", page=PAGE)
    card = (fake_hub.store_dir / "aegean-ai__d" / "v1" / "README.md").read_text()
    assert card.startswith("---\nlicense: cc-by-4.0\n---\n")
    assert "Demos." in card and f"[{PAGE}]({PAGE})" in card
    assert "| seed | 1 |" in card


def test_refresh_card_rewrites_readme_without_a_new_tag(fake_hub, monkeypatch):
    monkeypatch.setenv("AEGEAN_TRAIN", "1")
    config = {"history_fields": ["iteration", "delivery"]}
    metrics = {"history": [[1, 0.5]]}
    hub.load_or_train_model("aegean-ai/r", "v1", Tiny, lambda: (Tiny(), metrics), config)
    uploads = []
    monkeypatch.setattr(
        hub, "_upload_card", lambda repo_id, repo_type, text: uploads.append((repo_id, repo_type, text))
    )
    text = hub.refresh_card("aegean-ai/r", "v1", "model", "Refreshed.", page=PAGE)
    assert uploads == [("aegean-ai/r", "model", text)]
    assert "Refreshed." in text and "| 1 | 0.5 |" in text and PAGE in text
    assert fake_hub.published == [("aegean-ai/r", "v1")]


def test_refresh_card_for_dataset_uses_dataset_card(fake_hub, monkeypatch):
    import datasets

    monkeypatch.setenv("AEGEAN_TRAIN", "1")
    hub.load_or_build_dataset("aegean-ai/d", "v1", lambda: datasets.Dataset.from_dict({"a": [1]}), {"seed": 1})
    monkeypatch.setattr(hub, "_upload_card", lambda *a: None)
    text = hub.refresh_card("aegean-ai/d", "v1", "dataset", "Demos.", page=PAGE)
    assert "cc-by-4.0" in text and "| seed | 1 |" in text and "## Metrics" not in text


def test_refresh_card_missing_tag_raises(fake_hub, monkeypatch):
    monkeypatch.setattr(hub, "_upload_card", lambda *a: None)
    with pytest.raises(RuntimeError):
        hub.refresh_card("aegean-ai/none", "v1", "model", "x")


def test_model_load_missing_trains_without_publishing(fake_hub, monkeypatch):
    monkeypatch.delenv("AEGEAN_TRAIN", raising=False)
    m, metrics = hub.load_or_train_model("aegean-ai/none", "v1", Tiny, lambda: (Tiny(), {"loss": 1.0}), {})
    assert metrics["loss"] == 1.0 and fake_hub.published == []


def test_model_load_fallback_normalizes_metrics(fake_hub, monkeypatch):
    import numpy as np

    monkeypatch.delenv("AEGEAN_TRAIN", raising=False)
    metrics_in = {"loss": torch.tensor(0.5), "ret": np.float32(2.0), "pair": (1, 2)}
    _, metrics = hub.load_or_train_model("aegean-ai/none", "v1", Tiny, lambda: (Tiny(), metrics_in), {})
    assert metrics == {"loss": 0.5, "ret": 2.0, "pair": [1, 2]}
    assert type(metrics["loss"]) is float and type(metrics["ret"]) is float


def test_unserializable_metrics_raise_and_keep_model(fake_hub, monkeypatch, capsys):
    monkeypatch.setenv("AEGEAN_TRAIN", "1")
    with pytest.raises(TypeError):
        hub.load_or_train_model("aegean-ai/m", "v1", Tiny, lambda: (Tiny(), {"curve": torch.zeros(3)}), {})
    out = capsys.readouterr().out
    kept = out.split("saved in ")[1].strip().rstrip(".")
    assert (pathlib.Path(kept) / "model.safetensors").exists()
    assert fake_hub.published == []
    shutil.rmtree(kept)


def test_load_mode_config_mismatch_names_steps(fake_hub, monkeypatch):
    monkeypatch.setenv("AEGEAN_TRAIN", "1")
    hub.load_or_train_model("aegean-ai/m", "v1", Tiny, lambda: (Tiny(), {}), {"steps": 8000})
    monkeypatch.delenv("AEGEAN_TRAIN")
    with pytest.raises(hub.ConfigMismatch) as e:
        hub.load_or_train_model("aegean-ai/m", "v1", Tiny, lambda: pytest.fail("trained"), {"steps": 4000})
    assert "steps: stored=8000, wanted=4000" in str(e.value)


def test_train_reuses_published_model_with_same_config(fake_hub, monkeypatch, capsys):
    monkeypatch.setenv("AEGEAN_TRAIN", "1")
    m0 = Tiny(4)
    hub.load_or_train_model("aegean-ai/m", "v1", Tiny, lambda: (m0, {"loss": 0.25}), {"steps": 8000})
    m1, metrics = hub.load_or_train_model("aegean-ai/m", "v1", Tiny, lambda: pytest.fail("trained"), {"steps": 8000})
    assert torch.equal(m0.lin.weight, m1.lin.weight) and metrics == {"loss": 0.25}
    assert "Reusing the published aegean-ai/m v1" in capsys.readouterr().out
    assert fake_hub.published == [("aegean-ai/m", "v1")]


def test_train_mismatch_raises_before_training(fake_hub, monkeypatch):
    monkeypatch.setenv("AEGEAN_TRAIN", "1")
    hub.load_or_train_model("aegean-ai/m", "v1", Tiny, lambda: (Tiny(), {}), {"steps": 8000})
    with pytest.raises(hub.ConfigMismatch) as e:
        hub.load_or_train_model("aegean-ai/m", "v1", Tiny, lambda: pytest.fail("trained"), {"steps": 4000})
    assert "steps" in str(e.value) and "choose a new version" in str(e.value)


def test_train_reuses_published_dataset_with_same_config(fake_hub, monkeypatch, capsys):
    monkeypatch.setenv("AEGEAN_TRAIN", "1")
    hub.load_or_build_dataset("aegean-ai/d", "v1", lambda: hub.tensors_to_dataset({"z": torch.arange(4)}), {"n": 4})
    ds = hub.load_or_build_dataset("aegean-ai/d", "v1", lambda: pytest.fail("built"), {"n": 4})
    assert hub.dataset_to_tensors(ds)["z"].tolist() == [0, 1, 2, 3]
    assert "Reusing the published aegean-ai/d v1" in capsys.readouterr().out


def test_train_dataset_mismatch_raises_before_building(fake_hub, monkeypatch):
    monkeypatch.setenv("AEGEAN_TRAIN", "1")
    hub.load_or_build_dataset("aegean-ai/d", "v1", lambda: hub.tensors_to_dataset({"z": torch.arange(4)}), {"n": 4})
    with pytest.raises(hub.ConfigMismatch) as e:
        hub.load_or_build_dataset("aegean-ai/d", "v1", lambda: pytest.fail("built"), {"n": 2000})
    assert "n: stored=4, wanted=2000" in str(e.value)


def test_train_creates_repo_before_training(fake_hub, monkeypatch):
    monkeypatch.setenv("AEGEAN_TRAIN", "1")
    fake_hub.deny_repo = True
    with pytest.raises(PermissionError):
        hub.load_or_train_model("aegean-ai/m", "v1", Tiny, lambda: pytest.fail("trained"), {})
    with pytest.raises(PermissionError):
        hub.load_or_build_dataset("aegean-ai/d", "v1", lambda: pytest.fail("built"), {})


def test_failed_publish_keeps_saved_folder(fake_hub, monkeypatch, capsys):
    monkeypatch.setenv("AEGEAN_TRAIN", "1")
    fake_hub.fail_publish = True
    with pytest.raises(RuntimeError, match="upload failed"):
        hub.load_or_train_model("aegean-ai/m", "v1", Tiny, lambda: (Tiny(), {"loss": 1.0}), {})
    kept = pathlib.Path(capsys.readouterr().out.split("kept in ")[1].strip().rstrip("."))
    assert (kept / "model.safetensors").exists() and (kept / hub.CONFIG_FILE).exists()
    shutil.rmtree(kept)


class FakeApi:
    """Stand-in for HfApi that records calls and holds a set of existing tags."""

    tags: set = set()
    calls: list = []

    def create_repo(self, repo_id, **kwargs):
        FakeApi.calls.append(("create_repo", repo_id))

    def list_repo_refs(self, repo_id, **kwargs):
        return SimpleNamespace(tags=[SimpleNamespace(name=t) for t in FakeApi.tags])

    def upload_folder(self, **kwargs):
        FakeApi.calls.append(("upload_folder", kwargs["repo_id"]))
        FakeApi.upload_kwargs = kwargs
        return SimpleNamespace(oid="abc123")

    def create_tag(self, repo_id, **kwargs):
        FakeApi.calls.append(("create_tag", kwargs))


def test_publish_tags_the_uploaded_commit(monkeypatch, tmp_path):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    FakeApi.tags, FakeApi.calls = set(), []
    hub._publish(tmp_path, "aegean-ai/m", "v1", "model")
    assert FakeApi.calls[-1] == ("create_tag", {"tag": "v1", "repo_type": "model", "revision": "abc123"})


def test_publish_deletes_files_the_new_version_does_not_have(monkeypatch, tmp_path):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    FakeApi.tags, FakeApi.calls = set(), []
    hub._publish(tmp_path, "aegean-ai/d", "v2", "dataset")
    assert FakeApi.upload_kwargs["delete_patterns"] == ["*"]


def test_publish_refuses_existing_tag(monkeypatch, tmp_path):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    FakeApi.tags, FakeApi.calls = {"v1"}, []
    with pytest.raises(hub.TagExists):
        hub._publish(tmp_path, "aegean-ai/m", "v1", "model")
    assert not any(c[0] == "upload_folder" for c in FakeApi.calls)


def test_image_parquet_is_about_one_byte_per_value(fake_hub, monkeypatch, capsys):
    n, c, h, w = 500, 3, 64, 64
    img = torch.rand(n, c, h, w)
    monkeypatch.setenv("AEGEAN_TRAIN", "1")
    ds = hub.tensors_to_dataset({"img": img, "a": torch.randint(0, 5, (n,))}, ("img",))
    hub.load_or_build_dataset("aegean-ai/d", "v1", lambda: ds, {"n": n})
    files = list(fake_hub("aegean-ai/d", "v1", "dataset").glob("data/*.parquet"))
    size = sum(f.stat().st_size for f in files)
    assert size <= 1.5 * n * c * h * w
    monkeypatch.delenv("AEGEAN_TRAIN")
    cols = hub.dataset_to_tensors(hub.load_or_build_dataset("aegean-ai/d", "v1", lambda: 1 / 0, {"n": n}), ("img",))
    assert cols["img"].shape == img.shape and cols["img"].dtype == torch.float32
    assert (cols["img"] - img).abs().max() <= 1 / 255 + 1e-6
    with capsys.disabled():
        print(f"\nPARQUET_BYTES {size} RAW_BYTES {n * c * h * w} RATIO {size / (n * c * h * w):.3f}")


def test_large_dataset_is_sharded(fake_hub, monkeypatch):
    monkeypatch.setenv("AEGEAN_TRAIN", "1")
    monkeypatch.setattr(hub, "SHARD_BYTES", 10_000)
    img = torch.rand(40, 3, 16, 16)
    hub.load_or_build_dataset("aegean-ai/d", "v1", lambda: hub.tensors_to_dataset({"img": img}, ("img",)), {})
    files = sorted(fake_hub("aegean-ai/d", "v1", "dataset").glob("data/*.parquet"))
    assert len(files) > 1 and files[0].name.endswith(f"-of-{len(files):05d}.parquet")
    monkeypatch.delenv("AEGEAN_TRAIN")
    cols = hub.dataset_to_tensors(hub.load_or_build_dataset("aegean-ai/d", "v1", lambda: 1 / 0, {}), ("img",))
    assert (cols["img"] - img).abs().max() <= 1 / 255 + 1e-6


def test_shard_count_never_leaves_an_empty_shard(fake_hub, monkeypatch):
    """5 rows over 4 byte-based shards would give [2, 2, 1, 0]; the count is recomputed from rows."""
    monkeypatch.setenv("AEGEAN_TRAIN", "1")
    ds = hub.tensors_to_dataset({"z": torch.arange(5)})
    monkeypatch.setattr(hub, "SHARD_BYTES", -(-ds.data.nbytes // 4))
    hub.load_or_build_dataset("aegean-ai/d", "v1", lambda: ds, {})
    files = sorted(fake_hub("aegean-ai/d", "v1", "dataset").glob("data/*.parquet"))
    assert len(files) == 3 and all(f.name.endswith("-of-00003.parquet") for f in files)
    monkeypatch.delenv("AEGEAN_TRAIN")
    out = hub.dataset_to_tensors(hub.load_or_build_dataset("aegean-ai/d", "v1", lambda: 1 / 0, {}))
    assert out["z"].tolist() == [0, 1, 2, 3, 4]


def test_failed_write_keeps_folder_and_prints_it(fake_hub, monkeypatch, capsys):
    monkeypatch.setenv("AEGEAN_TRAIN", "1")

    def broken(ds, data_dir):
        raise OSError("disk full")

    monkeypatch.setattr(hub, "_write_parquet", broken)
    with pytest.raises(OSError, match="disk full"):
        hub.load_or_build_dataset("aegean-ai/d", "v1", lambda: hub.tensors_to_dataset({"z": torch.arange(2)}), {})
    kept = pathlib.Path(capsys.readouterr().out.split("kept in ")[1].strip().rstrip("."))
    assert kept.is_dir() and (kept / "data").is_dir()
    shutil.rmtree(kept)


def test_quiet_hides_prints_and_restores_progress_bars(capsys):
    """_quiet swallows library prints and puts the progress-bar settings back."""
    import datasets
    from huggingface_hub.utils import are_progress_bars_disabled

    hub_before = are_progress_bars_disabled()
    ds_before = datasets.is_progress_bar_enabled()
    with hub._quiet():
        print("Loading weights from local directory")
        assert are_progress_bars_disabled()
        assert not datasets.is_progress_bar_enabled()
    assert capsys.readouterr().out == ""
    assert are_progress_bars_disabled() == hub_before
    assert datasets.is_progress_bar_enabled() == ds_before
