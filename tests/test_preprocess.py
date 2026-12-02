import numpy as np
import pandas as pd
import pytest

from src.config import LABEL_COL, SEED
from src.preprocess import clean, make_split


def make_df(n=40):
    rng = np.random.default_rng(SEED)
    df = pd.DataFrame(rng.random((n, 3)), columns=["a", "b", "c"])
    df[LABEL_COL] = ["true", "false"] * (n // 2)
    return df


def test_clean_no_missing_and_binary_label():
    df = make_df()
    df.loc[0, "a"] = np.nan
    out = clean(df)
    assert out.isna().sum().sum() == 0
    assert set(out[LABEL_COL].unique()) == {0, 1}


def test_clean_dedup():
    df = make_df()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    out = clean(df)
    assert len(out) == 40


def test_clean_conflict_majority_and_tie():
    df = make_df(10)
    # 三行特征相同：两 true 一 false → 保留多数 true
    df.loc[1, ["a", "b", "c"]] = df.loc[0, ["a", "b", "c"]].values
    df.loc[2, ["a", "b", "c"]] = df.loc[0, ["a", "b", "c"]].values
    df.loc[1, LABEL_COL] = "true"
    df.loc[2, LABEL_COL] = "false"
    # 两行特征相同：row3=false, row4=true → 平局剔除
    df.loc[4, ["a", "b", "c"]] = df.loc[3, ["a", "b", "c"]].values
    out = clean(df)
    key = tuple(df.loc[0, ["a", "b", "c"]])
    group = out[(out["a"] == key[0]) & (out["b"] == key[1]) & (out["c"] == key[2])]
    assert len(group) == 1 and group[LABEL_COL].iloc[0] == 1
    key2 = tuple(df.loc[3, ["a", "b", "c"]])
    group2 = out[(out["a"] == key2[0]) & (out["b"] == key2[1]) & (out["c"] == key2[2])]
    assert len(group2) == 0


def test_clean_invalid_label_raises():
    df = make_df()
    df.loc[0, LABEL_COL] = "maybe"
    with pytest.raises(ValueError):
        clean(df)


def test_split_stratified_and_deterministic():
    df = clean(make_df(200))
    s1 = make_split(df)
    s2 = make_split(df)
    pd.testing.assert_frame_equal(s1, s2)
    tr = s1[s1["split"] == "train"]["index"]
    te = s1[s1["split"] == "test"]["index"]
    assert len(te) == 40 and len(tr) == 160
    assert abs(df.loc[tr, LABEL_COL].mean() - df.loc[te, LABEL_COL].mean()) < 1e-9