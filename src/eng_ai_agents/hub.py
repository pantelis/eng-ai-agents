"""Load or train, publish and tag models and datasets on the Hugging Face Hub."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import pathlib
import shutil
import tempfile
from http import HTTPStatus
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    import datasets
    import torch

CONFIG_FILE = "aegean_config.json"


class ConfigMismatch(ValueError):
    """Raised when a stored artifact was built with a different configuration."""


def artifact_mode() -> str:
    """Return whether a notebook loads published artifacts or trains them.

    Reads the AEGEAN_TRAIN environment variable. The value "1" selects training.

    Returns:
        "train" when AEGEAN_TRAIN is "1", otherwise "load".
    """
    return "train" if os.environ.get("AEGEAN_TRAIN") == "1" else "load"


def _normalize(config: dict) -> dict:
    """Round-trip a dictionary through JSON so tuples and lists compare equal.

    Args:
        config: A JSON-serializable configuration dictionary.

    Returns:
        The same content with tuples turned into lists.
    """
    return json.loads(json.dumps(config, sort_keys=True))


LOAD_HINT = "Set AEGEAN_TRAIN=1 to train a new artifact with the wanted configuration."


def check_config(stored: dict, wanted: dict, repo_id: str, hint: str = LOAD_HINT) -> None:
    """Check that the configuration stored on the Hub matches the one a notebook wants.

    Both dictionaries are compared after a JSON round trip. A key present in only
    one of them counts as a difference.

    Args:
        stored: The configuration recorded with the published artifact.
        wanted: The configuration the notebook asks for.
        repo_id: The Hub repository id, used in the error message.
        hint: The advice that ends the error message. By default it tells the
            reader to set AEGEAN_TRAIN=1.

    Returns:
        None.

    Raises:
        ConfigMismatch: If the two configurations differ. The message lists each
            differing key with both values, followed by hint.
    """
    a, b = _normalize(stored), _normalize(wanted)
    missing = "<absent>"
    diffs = [
        f"{key}: stored={a.get(key, missing)!r}, wanted={b.get(key, missing)!r}"
        for key in sorted(set(a) | set(b))
        if a.get(key, missing) != b.get(key, missing)
    ]
    if diffs:
        raise ConfigMismatch(
            f"{repo_id} was built with a different configuration ({'; '.join(diffs)}). {hint}"
        )


class TagExists(RuntimeError):
    """Raised when a Hub repository already has the version tag being published."""


SHARD_BYTES = 256 * 2**20
"""Approximate upper bound, in bytes of in-memory Arrow data, for one parquet shard."""


@contextlib.contextmanager
def _quiet():
    """Silence download progress bars and library prints while an artifact loads.

    A book page that loads a published artifact should show its own results, not
    huggingface_hub's "Fetching N files" bars, the datasets library's "Generating
    train split" bar, or the "Loading weights from local directory" line that
    PyTorchModelHubMixin prints. Errors still propagate, and stderr is left alone
    so warnings stay visible. The progress-bar settings are restored on exit.

    Yields:
        None.
    """
    from huggingface_hub.utils import are_progress_bars_disabled, disable_progress_bars, enable_progress_bars

    hub_was_off = are_progress_bars_disabled()
    ds_was_on = None
    try:
        import datasets as _ds

        ds_was_on = _ds.is_progress_bar_enabled()
        _ds.disable_progress_bars()
    except (ImportError, AttributeError):
        pass
    disable_progress_bars()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        if not hub_was_off:
            enable_progress_bars()
        if ds_was_on:
            _ds.enable_progress_bars()


def _download(repo_id: str, version: str, repo_type: str) -> pathlib.Path | None:
    """Download one tagged revision of a Hub repository.

    Args:
        repo_id: The Hub repository id, such as "aegean-ai/name".
        version: The tag to download.
        repo_type: Either "dataset" or "model".

    Returns:
        The local snapshot folder, or None when the repository or tag is missing or
        the Hub cannot be reached. A line naming the reason is printed in both cases.
        The Hub counts as unreachable when huggingface_hub raises
        LocalEntryNotFoundError, which it does in offline mode and when a connection
        fails with no cached copy. Without a token the Hub answers 401 both for a
        missing repository and for a private one, so that case also returns None.
        A 401 with a token configured, a gated repository (403) and other HTTP
        errors, such as 429 and 5xx, propagate.
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

    unreachable: tuple[type[BaseException], ...] = ()
    try:
        from huggingface_hub.errors import LocalEntryNotFoundError

        unreachable += (LocalEntryNotFoundError,)
    except ImportError:
        pass
    try:
        # httpx2 in huggingface_hub 2.x, httpx in late 1.x releases
        from huggingface_hub.utils import httpx

        unreachable += (httpx.TransportError,)
    except ImportError:
        pass
    try:
        import requests

        unreachable += (requests.ConnectionError, requests.Timeout)
    except ImportError:
        pass
    try:
        from huggingface_hub.errors import OfflineModeIsEnabled

        unreachable += (OfflineModeIsEnabled,)
    except ImportError:
        pass

    from huggingface_hub.errors import GatedRepoError

    try:
        with _quiet():
            return pathlib.Path(snapshot_download(repo_id, repo_type=repo_type, revision=version))
    except GatedRepoError:
        raise
    except RepositoryNotFoundError as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        unauthorized = status == HTTPStatus.UNAUTHORIZED
        if unauthorized and _has_token():
            raise
        if unauthorized:
            print(f"{repo_id} {version} was not found on the Hub, or it is private and no token is set.")
        else:
            print(f"{repo_id} {version} was not found on the Hub (repository or tag missing).")
    except RevisionNotFoundError:
        print(f"{repo_id} {version} was not found on the Hub (repository or tag missing).")
    except unreachable:
        print(f"The Hub could not be reached for {repo_id} {version}.")
    return None


def _has_token() -> bool:
    """Tell whether a Hugging Face token is configured.

    Returns:
        True if huggingface_hub finds a token in HF_TOKEN or the local token file.
    """
    from huggingface_hub import get_token

    return get_token() is not None


def _tag_exists(repo_id: str, version: str, repo_type: str) -> bool:
    """Tell whether a Hub repository already has a tag.

    Args:
        repo_id: The Hub repository id, such as "aegean-ai/name".
        version: The tag to look for.
        repo_type: Either "dataset" or "model".

    Returns:
        True if the repository exists and has the tag, False if the repository or
        the tag is missing. Other errors, such as no network, propagate.
    """
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        refs = HfApi().list_repo_refs(repo_id, repo_type=repo_type)
    except RepositoryNotFoundError:
        return False
    return any(tag.name == version for tag in refs.tags)


def _ensure_repo(repo_id: str, repo_type: str, *, private: bool = False) -> None:
    """Create a Hub repository if it does not exist yet.

    Called before any building or training, so a missing token or a 403 shows up
    before the expensive work starts.

    Args:
        repo_id: The Hub repository id, such as "aegean-ai/name".
        repo_type: Either "dataset" or "model".
        private: Whether a newly created repository is private. Defaults to public.

    Returns:
        None.
    """
    from huggingface_hub import HfApi

    HfApi().create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True)


def _publish(local_dir: pathlib.Path, repo_id: str, version: str, repo_type: str, *, private: bool = False) -> None:
    """Create a Hub repository (public by default), upload a folder to it and tag the upload.

    The tag points at the commit the upload created, so a later commit by someone
    else cannot end up under the tag. An existing tag is never moved.

    Args:
        local_dir: The folder whose content is uploaded.
        repo_id: The Hub repository id, such as "aegean-ai/name".
        version: The tag to create on the uploaded revision.
        repo_type: Either "dataset" or "model".
        private: Whether a newly created repository is private. Defaults to public.

    Returns:
        None.

    Raises:
        TagExists: If the repository already has the tag. Nothing is uploaded then.
    """
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True)
    refs = api.list_repo_refs(repo_id, repo_type=repo_type)
    if any(tag.name == version for tag in refs.tags):
        raise TagExists(f"{repo_id} already has the tag {version}. Choose a new version.")
    # Delete remote files the new version does not have, such as shards of an older
    # version with a different shard count. The upload itself is kept, and so is
    # .gitattributes, which huggingface_hub never deletes.
    commit = api.upload_folder(folder_path=str(local_dir), repo_id=repo_id, repo_type=repo_type, delete_patterns=["*"])
    api.create_tag(repo_id, tag=version, repo_type=repo_type, revision=commit.oid)


def _published_folder(repo_id: str, version: str, repo_type: str, config: dict) -> pathlib.Path | None:
    """In train mode, find out whether the version is already published and usable.

    Args:
        repo_id: The Hub repository id, such as "aegean-ai/name".
        version: The tag being published.
        repo_type: Either "dataset" or "model".
        config: The configuration the caller would train or build with.

    Returns:
        The downloaded folder of the published version if the tag exists and its
        stored configuration equals config, or None if the tag does not exist yet.
        In the second case the repository has been created, so permission errors
        surface before any training.

    Raises:
        ConfigMismatch: If the tag exists with a different configuration. Nothing
            is built or trained then.
        RuntimeError: If the tag exists but its files cannot be downloaded.
    """
    if not _tag_exists(repo_id, version, repo_type):
        _ensure_repo(repo_id, repo_type)
        return None
    folder = _download(repo_id, version, repo_type)
    if folder is None:
        raise RuntimeError(f"{repo_id} has the tag {version}, but it could not be downloaded.")
    check_config(
        json.loads((folder / CONFIG_FILE).read_text()),
        config,
        repo_id,
        hint=f"Tags are never overwritten: choose a new version instead of {version}.",
    )
    print(f"Reusing the published {repo_id} {version}; nothing is trained or published.")
    return folder


def _save_and_publish(write: Callable[[pathlib.Path], None], repo_id: str, version: str, repo_type: str) -> None:
    """Write files to a fresh folder and publish it, keeping the folder if anything fails.

    The folder is deleted after a successful publish. If writing or publishing
    raises, the folder is kept, its path is printed and the error propagates.

    Args:
        write: Fills the folder it is given with the files to upload.
        repo_id: The Hub repository id, such as "aegean-ai/name".
        version: The tag to create.
        repo_type: Either "dataset" or "model".

    Returns:
        None.
    """
    root = pathlib.Path(tempfile.mkdtemp(prefix=f"aegean-{repo_type}-"))
    try:
        write(root)
        _publish(root, repo_id, version, repo_type)
    except BaseException:
        print(f"Publishing {repo_id} {version} failed. The saved files are kept in {root}.")
        raise
    shutil.rmtree(root, ignore_errors=True)


def _image_column(tensor: torch.Tensor):
    """Encode a batch of float images in [0, 1] as one raw uint8 byte string per row.

    Args:
        tensor: A tensor of shape (n, ...) with values in [0, 1].

    Returns:
        A pyarrow StructArray with n rows. Field "bytes" holds the row's pixels as
        uint8 in C order; field "shape" holds the per-row shape (the tensor shape
        without its first axis).
    """
    import numpy as np
    import pyarrow as pa

    pixels = np.ascontiguousarray((tensor.clamp(0, 1) * 255).round().byte().numpy())
    n = pixels.shape[0]
    shape = list(pixels.shape[1:])
    row = int(np.prod(shape, dtype=np.int64))
    offsets = np.arange(n + 1, dtype=np.int64) * row
    data = pa.Array.from_buffers(pa.large_binary(), n, [None, pa.py_buffer(offsets), pa.py_buffer(pixels.reshape(-1))])
    shapes = pa.array([shape] * n, type=pa.list_(pa.int64()))
    return pa.StructArray.from_arrays([data, shapes], names=["bytes", "shape"])


def _decode_image_column(column) -> torch.Tensor:
    """Turn a column made by _image_column back into a float32 tensor in [0, 1].

    Args:
        column: A pyarrow ChunkedArray or StructArray with "bytes" and "shape" fields.

    Returns:
        A float32 tensor of shape (n, *shape).

    Raises:
        ValueError: If the rows do not all have the same shape.
    """
    import numpy as np
    import pyarrow as pa
    import torch

    if isinstance(column, pa.ChunkedArray):
        column = column.combine_chunks()
    data, shapes = column.flatten()
    n = len(column)
    if n == 0:
        return torch.empty(0)
    shape = shapes[0].as_py()
    if shapes.value_lengths().unique().to_pylist() != [len(shape)] or (
        shapes.flatten().to_numpy().reshape(n, len(shape)) != np.asarray(shape)
    ).any():
        raise ValueError("All images in a column must have the same shape.")
    data = data.cast(pa.large_binary())
    offsets = np.frombuffer(data.buffers()[1], dtype=np.int64)[data.offset : data.offset + n + 1]
    raw = np.frombuffer(data.buffers()[2], dtype=np.uint8)[offsets[0] : offsets[-1]]
    pixels = raw.reshape(n, *shape).copy()
    return torch.from_numpy(pixels).float() / 255


def tensors_to_dataset(columns: dict[str, torch.Tensor], image_keys: tuple[str, ...] = ()) -> datasets.Dataset:
    """Turn a dictionary of tensors into a Hugging Face dataset.

    Args:
        columns: Maps a column name to a tensor whose first axis indexes the rows.
        image_keys: Names of columns holding float images in [0, 1]. Each row is
            stored as raw uint8 bytes in [0, 255] with its shape beside it, so the
            parquet file holds about one byte per pixel value.

    Returns:
        A dataset with one row per index of the first axis.
    """
    import datasets
    import pyarrow as pa

    arrays = {}
    plain = {name: t.detach().cpu().numpy() for name, t in columns.items() if name not in image_keys}
    if plain:
        table = datasets.Dataset.from_dict(plain).data.table
        arrays.update({name: table.column(name) for name in table.column_names})
    for name, tensor in columns.items():
        if name in image_keys:
            arrays[name] = _image_column(tensor.detach().cpu())
    table = pa.table({name: arrays[name] for name in columns})
    return datasets.Dataset(datasets.table.InMemoryTable(table))


def dataset_to_tensors(
    ds: datasets.Dataset, image_keys: tuple[str, ...] = (), device: str | torch.device = "cpu"
) -> dict[str, torch.Tensor]:
    """Turn a dataset back into a dictionary of tensors.

    Args:
        ds: A dataset made by tensors_to_dataset.
        image_keys: Names of columns stored as uint8 bytes. They come back as float32
            in [0, 1] with their original shape.
        device: The device the tensors are placed on.

    Returns:
        Maps each column name to a tensor with one row per dataset row.
    """
    import numpy as np
    import torch

    plain = [name for name in ds.column_names if name not in image_keys]
    data = ds.select_columns(plain).with_format("numpy")[:] if plain else {}
    table = ds.with_format("arrow")[:] if image_keys else None
    out = {}
    for name in ds.column_names:
        if name in image_keys:
            t = _decode_image_column(table.column(name))
        else:
            t = torch.from_numpy(np.asarray(data[name]))
        out[name] = t.to(device)
    return out


def _write_parquet(ds: datasets.Dataset, data_dir: pathlib.Path) -> None:
    """Write a dataset as zstd-compressed parquet shards named train-XXXXX-of-YYYYY.parquet.

    Args:
        ds: The dataset to write.
        data_dir: The folder that receives the shards.

    Returns:
        None.
    """
    import math

    import pyarrow.parquet as pq

    schema = ds.features.arrow_schema
    table = ds.with_format("arrow")[:].cast(schema)
    n = len(table)
    shards = max(1, math.ceil(table.nbytes / SHARD_BYTES))
    rows = max(1, math.ceil(n / shards))
    shards = max(1, math.ceil(n / rows))
    for i in range(shards):
        part = table.slice(i * rows, rows)
        pq.write_table(part, str(data_dir / f"train-{i:05d}-of-{shards:05d}.parquet"), compression="zstd")


def _json_metrics(metrics: dict) -> dict:
    """Convert a metrics dictionary to plain JSON values.

    Numpy scalars and one-element tensors or arrays become Python numbers. Tuples
    become lists.

    Args:
        metrics: The metrics returned by a training function.

    Returns:
        The metrics after a JSON round trip.

    Raises:
        TypeError: If a value cannot be turned into JSON unambiguously.
    """

    def scalar(value):
        """Return value.item() for one-element numpy or torch values, else raise TypeError."""
        if hasattr(value, "item") and _numel(value) == 1:
            return value.item()
        raise TypeError(f"metric value {value!r} of type {type(value).__name__} is not JSON-serializable")

    return json.loads(json.dumps(metrics, default=scalar))


def _numel(value) -> int:
    """Return the number of elements of a numpy or torch value.

    Args:
        value: A numpy scalar or array, or a torch tensor.

    Returns:
        The element count, or 0 when it cannot be determined.
    """
    if hasattr(value, "numel"):
        return int(value.numel())
    size = getattr(value, "size", None)
    return int(size) if isinstance(size, int) else 0


def _card_value(value) -> str:
    """Format one metric for the model card table without dumping long contents.

    Args:
        value: A plain JSON value from the metrics dictionary.

    Returns:
        A list as "list of N values", a dictionary as "dict of N entries", and any
        other value as a table cell (floats with three significant digits).
    """
    if isinstance(value, list):
        return f"list of {len(value)} values"
    if isinstance(value, dict):
        return f"dict of {len(value)} entries"
    return _cell(value)


def _cell(value) -> str:
    """Format one value for a card table cell.

    Args:
        value: A plain JSON value.

    Returns:
        "n/a" for NaN, a float with three significant digits, a list joined by
        commas, and any other value as its string form.
    """
    if isinstance(value, float):
        return "n/a" if math.isnan(value) else f"{value:.3g}"
    if isinstance(value, list):
        return ", ".join(_cell(v) for v in value)
    return str(value)


def _table(header: list[str], rows: list[list[str]]) -> str:
    """Write a markdown table.

    Args:
        header: The column names.
        rows: The cells of each row, already formatted as strings.

    Returns:
        The table as markdown lines joined by newlines.
    """
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _card_head(license_id: str, text: str, page: str, config: dict) -> str:
    """Write the part shared by model and dataset cards.

    Args:
        license_id: The license identifier for the card metadata.
        text: The description written by the page.
        page: The URL of the book page that trains and uses the artifact, or "".
        config: The configuration stored beside the artifact.

    Returns:
        The metadata block, the description, the page link and the configuration table.
    """
    parts = [f"---\nlicense: {license_id}\n---", text]
    if page:
        parts.append(f"Book page: [{page}]({page})")
    if config:
        rows = [[key, _cell(value)] for key, value in sorted(config.items())]
        parts.append("## Configuration\n\n" + _table(["key", "value"], rows))
    return "\n\n".join(part for part in parts if part)


def model_card(
    text: str, config: dict, metrics: dict, *, page: str = "", history_fields: list[str] | None = None
) -> str:
    """Write the README of a model repository.

    A metric named "history" whose rows all have one value per history field is
    written as its own table. The field names come from history_fields, or else
    from the "history_fields" entry of config. Other lists and dictionaries are
    summarized by their length.

    Args:
        text: The description written by the page.
        config: The configuration the model was trained with.
        metrics: The metrics stored beside the model, as plain JSON values.
        page: The URL of the book page that trains and uses the model, or "".
        history_fields: Column names for the history rows, overriding config.

    Returns:
        The card as markdown.
    """
    fields = history_fields or config.get("history_fields")
    history = metrics.get("history")
    tabulate = bool(fields) and isinstance(history, list) and bool(history)
    tabulate = tabulate and all(isinstance(row, list) and len(row) == len(fields) for row in history)
    scalars = [[key, _card_value(value)] for key, value in metrics.items() if not (tabulate and key == "history")]
    parts = [_card_head("apache-2.0", text, page, config)]
    if metrics:
        body = _table(["metric", "value"], scalars) if scalars else ""
        if tabulate:
            body += ("\n\n" if body else "") + "Training history:\n\n"
            body += _table(list(fields), [[_cell(v) for v in row] for row in history])
        parts.append("## Metrics\n\n" + body)
    return "\n\n".join(parts) + "\n"


def dataset_card(text: str, config: dict, *, page: str = "") -> str:
    """Write the README of a dataset repository.

    Args:
        text: The description written by the page.
        config: The configuration the dataset was built with.
        page: The URL of the book page that builds and uses the dataset, or "".

    Returns:
        The card as markdown.
    """
    return _card_head("cc-by-4.0", text, page, config) + "\n"


def _upload_card(repo_id: str, repo_type: str, text: str) -> None:
    """Upload a README to the main branch of a Hub repository. Tags are not moved.

    Args:
        repo_id: The Hub repository id, such as "aegean-ai/name".
        repo_type: Either "dataset" or "model".
        text: The new README content.

    Returns:
        None.
    """
    from huggingface_hub import HfApi

    HfApi().upload_file(
        path_or_fileobj=text.encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message="Update the card",
    )


def refresh_card(
    repo_id: str,
    version: str,
    repo_type: str,
    text: str,
    *,
    page: str = "",
    history_fields: list[str] | None = None,
) -> str:
    """Rewrite the card of a published artifact from its stored configuration and metrics.

    The new README goes to the main branch. The tag keeps pointing at the
    published revision, so the weights, data, configuration and metrics that
    pages load do not change.

    Args:
        repo_id: The Hub repository id, such as "aegean-ai/name".
        version: The tag whose configuration and metrics the card describes.
        repo_type: Either "dataset" or "model".
        text: The description written by the page.
        page: The URL of the book page that uses the artifact, or "".
        history_fields: Column names for a model's history rows, overriding config.

    Returns:
        The uploaded card.

    Raises:
        RuntimeError: If the tagged revision cannot be downloaded.
    """
    folder = _download(repo_id, version, repo_type)
    if folder is None:
        raise RuntimeError(f"{repo_id} {version} could not be downloaded.")
    config = json.loads((folder / CONFIG_FILE).read_text())
    if repo_type == "dataset":
        card = dataset_card(text, config, page=page)
    else:
        metrics = json.loads((folder / "metrics.json").read_text())
        card = model_card(text, config, metrics, page=page, history_fields=history_fields)
    _upload_card(repo_id, repo_type, card)
    return card


def _metrics_or_keep(model: torch.nn.Module, metrics: dict) -> dict:
    """Normalize metrics, saving the model to a kept folder first if that fails.

    Args:
        model: The trained model.
        metrics: The metrics returned by the training function.

    Returns:
        The metrics as plain JSON values.

    Raises:
        TypeError: If the metrics are not JSON-serializable. The model is saved
            before the error propagates, and the folder is printed.
    """
    try:
        return _json_metrics(metrics)
    except TypeError:
        keep = pathlib.Path(tempfile.mkdtemp(prefix="aegean-model-"))
        model.save_pretrained(str(keep))
        print(f"The metrics are not JSON-serializable. The trained model is saved in {keep}.")
        raise


def load_or_build_dataset(
    repo_id: str,
    version: str,
    build: Callable[[], datasets.Dataset],
    config: dict,
    card: str = "",
    *,
    page: str = "",
) -> datasets.Dataset:
    """Load a published dataset, or build it and optionally publish it.

    In load mode the tagged dataset is downloaded and its stored configuration is
    checked against config. If the repository is missing or the Hub cannot be
    reached, the dataset is built locally and nothing is published. In train mode
    an existing tag with the same configuration is loaded and reused, and an
    existing tag with another configuration is an error. Otherwise the repository
    is created, the dataset is built and it is published under the tag. If
    publishing fails, the written files are kept and their folder is printed.

    Args:
        repo_id: The Hub repository id, such as "aegean-ai/name".
        version: The tag identifying the published dataset.
        build: Builds the dataset when it cannot be loaded.
        config: The configuration the dataset is built with, stored beside the data.
        card: The description at the top of the repository README.
        page: The URL of the book page that builds and uses the dataset, linked from the README.

    Returns:
        The dataset.

    Raises:
        ConfigMismatch: If the stored configuration differs from config. In train
            mode this happens before build is called.
        TagExists: In train mode, if another process creates the tag between the
            check and the upload.
    """
    import datasets

    def read(folder: pathlib.Path) -> datasets.Dataset:
        """Read the parquet shards of a downloaded dataset folder."""
        with _quiet():
            return datasets.load_dataset("parquet", data_files=str(folder / "data" / "train-*.parquet"), split="train")

    if artifact_mode() == "load":
        folder = _download(repo_id, version, "dataset")
        if folder is not None:
            stored = json.loads((folder / CONFIG_FILE).read_text())
            check_config(stored, config, repo_id)
            return read(folder)
        print("Building the dataset locally; nothing is published.")
        return build()
    folder = _published_folder(repo_id, version, "dataset", config)
    if folder is not None:
        return read(folder)
    ds = build()

    def write(root: pathlib.Path) -> None:
        """Write the parquet shards, the configuration and the card into root."""
        (root / "data").mkdir()
        _write_parquet(ds, root / "data")
        (root / CONFIG_FILE).write_text(json.dumps(_normalize(config), indent=2))
        (root / "README.md").write_text(dataset_card(card, _normalize(config), page=page))

    _save_and_publish(write, repo_id, version, "dataset")
    return ds


def load_or_train_model(
    repo_id: str,
    version: str,
    model_cls: type,
    train: Callable[[], tuple[torch.nn.Module, dict]],
    config: dict,
    card: str = "",
    device: str | torch.device = "cpu",
    *,
    page: str = "",
) -> tuple[torch.nn.Module, dict]:
    """Load a published model, or train it and optionally publish it.

    In load mode the tagged model is downloaded and its stored configuration is
    checked against config. If the repository is missing or the Hub cannot be
    reached, the model is trained locally and nothing is published. In train mode
    an existing tag with the same configuration is loaded and reused, and an
    existing tag with another configuration is an error. Otherwise the repository
    is created, the model is trained and it is published under the tag. If
    publishing fails, the saved weights are kept and their folder is printed.

    Args:
        repo_id: The Hub repository id, such as "aegean-ai/name".
        version: The tag identifying the published model.
        model_cls: The model class. It must subclass huggingface_hub.PyTorchModelHubMixin.
        train: Trains the model. Returns the model and a metrics dictionary whose
            values are JSON-serializable or numpy or torch scalars.
        config: The configuration the model is trained with, stored beside the weights.
        card: The description at the top of the repository README.
        device: The device the returned model is placed on.
        page: The URL of the book page that trains and uses the model, linked from the README.

    Returns:
        The model in eval mode on device, and the metrics dictionary as plain JSON values.

    Raises:
        ConfigMismatch: If the stored configuration differs from config. In train
            mode this happens before train is called.
        TagExists: In train mode, if another process creates the tag between the
            check and the upload.
        TypeError: If the metrics cannot be turned into JSON. The model is saved first.
    """

    def read(folder: pathlib.Path) -> tuple[torch.nn.Module, dict]:
        """Load the weights and metrics of a downloaded model folder."""
        with _quiet():
            model = model_cls.from_pretrained(str(folder))
        metrics = json.loads((folder / "metrics.json").read_text())
        return model.to(device).eval(), metrics

    if artifact_mode() == "load":
        folder = _download(repo_id, version, "model")
        if folder is not None:
            check_config(json.loads((folder / CONFIG_FILE).read_text()), config, repo_id)
            return read(folder)
        print("Training the model locally; nothing is published.")
        model, metrics = train()
        return model.to(device).eval(), _metrics_or_keep(model, metrics)
    folder = _published_folder(repo_id, version, "model", config)
    if folder is not None:
        return read(folder)
    model, metrics = train()
    metrics = _metrics_or_keep(model, metrics)

    def write(root: pathlib.Path) -> None:
        """Write the weights, the configuration, the metrics and the card into root."""
        model.save_pretrained(str(root))
        (root / CONFIG_FILE).write_text(json.dumps(_normalize(config), indent=2))
        (root / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (root / "README.md").write_text(model_card(card, _normalize(config), metrics, page=page))

    _save_and_publish(write, repo_id, version, "model")
    return model.to(device).eval(), metrics
