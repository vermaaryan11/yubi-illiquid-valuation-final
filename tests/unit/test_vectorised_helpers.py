"""Optimised helpers must equal their straightforward reference implementations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from src.features.builders import concat_keys
from src.uncertainty.ood import reason_text


@settings(derandomize=True, max_examples=50, deadline=None)
@given(n=st.integers(0, 40), m=st.integers(1, 20), density=st.floats(0.0, 1.0), seed=st.integers(0, 999))
def test_reason_text_matches_per_row_join(n: int, m: int, density: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    mat = rng.random((n, m)) < density
    names = [f"r{i}" for i in range(m)]
    ref = [";".join(k for k, on in zip(names, row, strict=True) if on) for row in mat]
    assert reason_text(mat, names) == ref


def test_concat_keys_matches_row_join() -> None:
    df = pd.DataFrame({"a": ["AA", "A", None, "BBB"], "b": ["t1", "t0", "t2", None], "c": [1.5, np.nan, 3.0, 4.0]})
    ref = df[["a", "b", "c"]].astype(str).agg("|".join, axis=1).to_numpy(dtype=str)
    assert np.array_equal(concat_keys(df, ["a", "b", "c"]), ref)
    assert concat_keys(df.iloc[:0], ["a", "b"]).shape == (0,)
    assert (concat_keys(df, []) == "*").all()
