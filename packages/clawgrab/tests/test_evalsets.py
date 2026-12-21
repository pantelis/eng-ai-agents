"""Tests of the published evaluation sets."""

import pyarrow.parquet as pq

from clawgrab.evalsets import eval_set, read_eval_set, write_eval_set
from clawgrab.layout import layout_id


def test_eval_set_order_and_sizes():
    """eval_set returns n reference specs then n random-start specs of the same indices."""
    specs = eval_set("validation", 5)
    assert len(specs) == 10
    assert [s.random_start for s in specs] == [False] * 5 + [True] * 5
    assert [s.index for s in specs] == list(range(5)) * 2
    assert specs[0].square_x == specs[5].square_x


def test_write_read_roundtrip(tmp_path):
    """Reading a written set gives equal specs and layout ids, with the documented columns."""
    path = tmp_path / "validation.parquet"
    write_eval_set("validation", 7, path)
    back = read_eval_set(path)
    want = eval_set("validation", 7)
    assert back == want
    assert [layout_id(s) for s in back] == [layout_id(s) for s in want]
    df = pq.read_table(path)
    assert df.num_rows == 7
    for c in ["split", "index", "seed", "layout_id", "layout_id_random", "square_x", "target",
              "template", "start_reference", "start_random"]:
        assert c in df.column_names
    assert str(df.schema.field("seed").type) == "uint64"
