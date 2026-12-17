import io

import pandas as pd

import app.app as app_module


def test_index_ok(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "系统首页".encode() in r.data


def test_pages_ok(client):
    for path in ["/data", "/analysis", "/models", "/predict", "/batch", "/report"]:
        assert client.get(path).status_code == 200, path


def test_report_page_has_conclusions(client):
    html = client.get("/report").get_data(as_text=True)
    assert "测试质量分析报告" in html
    assert "前 20%" in html


def test_overview_fields(client):
    d = client.get("/api/overview").get_json()
    assert d["n_rows"] > 0
    assert {"class_dist", "corr", "level_stats", "compare", "density"} <= set(d)
    rates = {x["level"]: x["defect_rate"] for x in d["level_stats"]}
    assert rates["高风险"] > rates["低风险"]
    assert len(d["corr"]["names"]) == len(d["corr"]["labels"])
    assert sum(x["count"] for x in d["density"]) == d["n_rows"]


def test_data_summary(client):
    d = client.get("/api/data-summary").get_json()
    assert d["n_features"] == 21 == len(d["stats"])
    assert d["n_train"] + d["n_test"] == d["n_rows"]


def test_dashboard(client):
    d = client.get("/api/dashboard").get_json()
    assert set(d["risk_counts"]) == {"高风险", "中风险", "低风险"}
    assert len(d["top_modules"]) == 8
    assert d["top_modules"][0]["probability"] >= d["top_modules"][-1]["probability"]
    assert len(d["metrics"]) == 3


def test_model_detail(client):
    d = client.get("/api/model-detail").get_json()
    cm = d["confusion"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == client.get("/api/data-summary").get_json()["n_test"]
    assert len(d["importance"]) == 10
    assert d["best_model"] in d["roc"]


def test_sample_kinds(client):
    for kind in ["high", "low", "random"]:
        d = client.get(f"/api/sample?kind={kind}").get_json()
        assert len(d["features"]) == 21 and d["module"].startswith("JM1-")


def test_predict_returns_explanation(client):
    features = client.get("/api/sample?kind=high").get_json()["features"]
    d = client.post("/api/predict", json=features).get_json()
    assert d["risk_level"] == "高风险"
    assert d["factors"] and d["suggestion"]
    assert all(f["percentile"] >= 75 for f in d["factors"])


def test_batch_template(client):
    r = client.get("/api/batch/template")
    df = pd.read_csv(io.BytesIO(r.data), encoding="utf-8-sig")
    assert df.columns[0] == "module" and len(df.columns) == 22


def _batch_csv(client, drop=None, n=30):
    df = pd.read_csv(app_module.CLEAN_CSV).head(n)
    df.insert(0, "module", [f"M{i}" for i in range(n)])
    if drop:
        df = df.drop(columns=drop)
    return io.BytesIO(df.to_csv(index=False).encode())


def test_batch_upload_valid(client):
    r = client.post("/api/batch", data={"file": (_batch_csv(client), "mods.csv")})
    assert r.status_code == 200
    d = r.get_json()
    assert d["source"] == "mods.csv" and d["summary"]["n_modules"] == 30
    probs = [row["probability"] for row in d["rows"]]
    assert probs == sorted(probs, reverse=True)
    assert d["rows"][0]["module"].startswith("M") and d["summary"]["has_label"]
    assert client.get("/api/batch/latest").get_json()["source"] == "mods.csv"


def test_batch_upload_without_label(client):
    r = client.post("/api/batch", data={"file": (_batch_csv(client, drop=["defects"]), "nolabel.csv")})
    d = r.get_json()
    assert r.status_code == 200 and not d["summary"]["has_label"]
    assert "actual" not in d["rows"][0]


def test_batch_missing_feature(client):
    r = client.post("/api/batch", data={"file": (_batch_csv(client, drop=["loc"]), "bad.csv")})
    assert r.status_code == 400
    assert "缺少特征列" in r.get_json()["error"]


def test_batch_non_numeric_rows_skipped(client):
    df = pd.read_csv(io.BytesIO(_batch_csv(client).getvalue()))
    df["loc"] = df["loc"].astype(object)
    df.loc[0, "loc"] = "abc"
    buf = io.BytesIO(df.to_csv(index=False).encode())
    d = client.post("/api/batch", data={"file": (buf, "x.csv")}).get_json()
    assert d["skipped"] == 1 and d["summary"]["n_modules"] == 29


def test_batch_demo_and_latest_default(client):
    latest = client.get("/api/batch/latest").get_json()
    assert "内置" in latest["source"] and latest["truncated"]
    d = client.post("/api/batch/demo").get_json()
    assert d["summary"]["n_modules"] == client.get("/api/data-summary").get_json()["n_test"]


def test_batch_and_report_export(client):
    r = client.get("/api/batch/export")
    assert r.status_code == 200 and "spreadsheetml" in r.mimetype
    assert len(pd.read_excel(io.BytesIO(r.data))) > 0
    r = client.get("/api/report/export")
    assert r.status_code == 200
    sheets = pd.read_excel(io.BytesIO(r.data), sheet_name=None)
    assert len(sheets) == 4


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