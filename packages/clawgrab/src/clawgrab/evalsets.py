"""The published validation and test sets: fixed layouts, each with a reference and a random start."""

import pyarrow as pa
import pyarrow.parquet as pq

from clawgrab.layout import EpisodeSpec, layout_id, sample_episode

SIZES = {"validation": 200, "test": 500}


def eval_set(split, n):
    """Specs of an evaluation set.

    Args:
        split: "validation" or "test".
        n: number of layouts.

    Returns:
        list of 2n EpisodeSpec: the reference-start specs of indices 0..n-1, then the random-start
        specs of the same indices.
    """
    return ([sample_episode(split, i, random_start=False) for i in range(n)]
            + [sample_episode(split, i, random_start=True) for i in range(n)])


def write_eval_set(split, n, path):
    """Write an evaluation set as Parquet, one row per layout with both starts.

    Columns: split, index, seed (uint64), layout_id (reference spec), layout_id_random (random
    spec), square_x (3 floats), target, template, start_reference (x, z), start_random (x, z).

    Args:
        split: "validation" or "test".
        n: number of layouts.
        path: output file path.

    Returns:
        None.
    """
    specs = eval_set(split, n)
    ref, rnd = specs[:n], specs[n:]
    table = pa.table({
        "split": pa.array([s.split for s in ref], pa.string()),
        "index": pa.array([s.index for s in ref], pa.int64()),
        "seed": pa.array([s.seed for s in ref], pa.uint64()),
        "layout_id": pa.array([layout_id(s) for s in ref], pa.string()),
        "layout_id_random": pa.array([layout_id(s) for s in rnd], pa.string()),
        "square_x": pa.array([list(s.square_x) for s in ref], pa.list_(pa.float64(), 3)),
        "target": pa.array([s.target for s in ref], pa.int64()),
        "template": pa.array([s.template for s in ref], pa.int64()),
        "start_reference": pa.array([list(s.start) for s in ref], pa.list_(pa.float64(), 2)),
        "start_random": pa.array([list(s.start) for s in rnd], pa.list_(pa.float64(), 2)),
    })
    pq.write_table(table, path)


def read_eval_set(path):
    """Read an evaluation set written by write_eval_set.

    Args:
        path: the Parquet file.

    Returns:
        list of EpisodeSpec in the order of eval_set: reference starts, then random starts.
    """
    rows = pq.read_table(path).to_pylist()
    out = []
    for key, rand in (("start_reference", False), ("start_random", True)):
        for r in rows:
            out.append(EpisodeSpec(r["split"], r["index"], int(r["seed"]), tuple(r["square_x"]), r["target"],
                                   r["template"], tuple(r[key]), rand))
    return out
