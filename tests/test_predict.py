import pandas as pd
import pytest

from src.config import CLEAN_CSV
from src.predict import predict_batch, predict_one


@pytest.fixture
def row():
    return pd.read_csv(CLEAN_CSV).iloc[0].drop("defects").to_dict()


def test_predict_one_valid(row):
    r = predict_one(row)
    assert 0.0 <= r["probability"] <= 1.0
    assert r["prediction"] in (0, 1)
    assert r["model"] and r["conclusion"]


def test_predict_one_missing_feature(row):
    del row["loc"]
    with pytest.raises(ValueError, match="缺少特征"):
        predict_one(row)


def test_predict_one_invalid_value(row):
    row["loc"] = "abc"
    with pytest.raises(ValueError, match="非法"):
        predict_one(row)


def test_predict_one_matches_batch(row):
    single = predict_one(row)
    batch = predict_batch(pd.DataFrame([row]))
    assert abs(single["probability"] - batch["defect_probability"].iloc[0]) < 1e-6