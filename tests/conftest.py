import pandas as pd
import pytest

import app.app as app_module
from app.app import create_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DB_PATH", tmp_path / "test.db")
    app_module._LAST_BATCH.clear()
    application = create_app()
    application.config["TESTING"] = True
    with application.test_client() as c:
        yield c
    app_module._LAST_BATCH.clear()


@pytest.fixture
def sample_features():
    df = pd.read_csv(app_module.CLEAN_CSV)
    return df.iloc[0].drop("defects").to_dict()


@pytest.fixture
def upload_csv(tmp_path):
    df = pd.read_csv(app_module.CLEAN_CSV)
    parts = [g.sample(n=min(len(g), 100), random_state=42) for _, g in df.groupby("defects")]
    path = tmp_path / "upload.csv"
    pd.concat(parts).to_csv(path, index=False)
    return path