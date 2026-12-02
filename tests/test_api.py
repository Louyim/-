import io

import pandas as pd


def test_index_ok(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "首页概览".encode() in r.data


def test_pages_ok(client):
    for path in ["/data", "/analysis", "/models", "/predict"]:
        assert client.get(path).status_code == 200


def test_overview_fields(client):
    d = client.get("/api/overview").get_json()
    assert d["n_rows"] > 0
    assert {"class_dist", "corr", "risk_top"} <= set(d)
    assert len(d["risk_top"]) == 15


def test_predict_valid_and_history(client, sample_features):
    r = client.post("/api/predict", json=sample_features)
    assert r.status_code == 200
    d = r.get_json()
    assert 0 <= d["probability"] <= 1 and d["id"] >= 1
    history = client.get("/api/predictions").get_json()
    assert history[0]["id"] == d["id"]


def test_predict_bad_body(client):
    assert client.post("/api/predict", json=[1, 2]).status_code == 400
    assert client.post("/api/predict", json={"loc": 1}).status_code == 400


def test_upload_empty_file(client):
    r = client.post("/api/upload", data={"file": (io.BytesIO(b""), "empty.csv")})
    assert r.status_code == 400
    assert r.get_json()["error"] == "空文件"


def test_upload_missing_columns(client):
    r = client.post("/api/upload", data={"file": (io.BytesIO(b"a,b\n1,2\n"), "bad.csv")})
    assert r.status_code == 400
    assert "缺少列" in r.get_json()["error"]


def test_upload_valid(client, upload_csv, tmp_path, monkeypatch):
    import app.app as app_module
    monkeypatch.setattr(app_module, "CLEAN_CSV", tmp_path / "clean.csv")
    monkeypatch.setattr(app_module, "SPLIT_INDEX_CSV", tmp_path / "split.csv")
    with open(upload_csv, "rb") as f:
        r = client.post("/api/upload", data={"file": (f, "upload.csv")})
    assert r.status_code == 200
    d = r.get_json()
    assert d["ok"] and d["n_rows"] == 200
    assert (tmp_path / "clean.csv").exists()


def test_retrain(client, monkeypatch):
    import app.app as app_module
    monkeypatch.setattr(app_module.train, "main", lambda: None)
    r = client.post("/api/retrain")
    assert r.status_code == 200
    d = r.get_json()
    assert d["ok"] and len(d["metrics"]) == 3


def test_export_excel(client, sample_features):
    client.post("/api/predict", json=sample_features)
    r = client.get("/api/export")
    assert r.status_code == 200
    assert "spreadsheetml" in r.mimetype
    df = pd.read_excel(io.BytesIO(r.data))
    assert len(df) == 1 and "probability" in df.columns