"""Flask 后端：flask --app app.app run --port 5000"""
import io
import sqlite3
from datetime import datetime

import pandas as pd
from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    send_file,
    send_from_directory,
)

from src import predict, preprocess, train
from src.config import (
    BASE_DIR,
    CLEAN_CSV,
    FIGURES_DIR,
    LABEL_COL,
    METRICS_CSV,
    SPLIT_INDEX_CSV,
)

DB_PATH = BASE_DIR / "instance" / "predictions.db"


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with get_db() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                model_name TEXT NOT NULL,
                input_summary TEXT NOT NULL,
                probability REAL NOT NULL,
                conclusion TEXT NOT NULL
            )"""
        )


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
    init_db()

    @app.get("/")
    def index():
        df = pd.read_csv(CLEAN_CSV)
        meta = predict.load_model()[1]
        with get_db() as conn:
            n_pred = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            recent = conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT 5"
            ).fetchall()
        stats = {
            "n_rows": len(df),
            "defect_rate": df[LABEL_COL].mean(),
            "model_name": meta["model_name"],
            "test_auc": meta["test_metrics"]["test_auc"],
            "n_pred": n_pred,
        }
        return render_template("index.html", stats=stats, recent=recent, active="index")

    @app.get("/data")
    def data_page():
        return render_template("data.html", active="data")

    @app.get("/analysis")
    def analysis_page():
        return render_template("analysis.html", active="analysis")

    @app.get("/models")
    def models_page():
        return render_template("models.html", active="models")

    @app.get("/predict")
    def predict_page():
        meta = predict.load_model()[1]
        return render_template("predict.html", features=meta["features"], active="predict")

    @app.get("/figures/<path:name>")
    def figures(name):
        return send_from_directory(FIGURES_DIR, name)

    @app.get("/api/overview")
    def api_overview():
        df = pd.read_csv(CLEAN_CSV)
        batch = predict.predict_batch(df)
        corr = df.corr(numeric_only=True).round(3)
        top = batch.sort_values("defect_probability", ascending=False).head(15)
        return jsonify({
            "n_rows": len(df),
            "defect_rate": float(df[LABEL_COL].mean()),
            "class_dist": {
                "normal": int((df[LABEL_COL] == 0).sum()),
                "defect": int((df[LABEL_COL] == 1).sum()),
            },
            "corr": {
                "labels": list(corr.columns),
                "values": [
                    [i, j, float(corr.iloc[i, j])]
                    for i in range(len(corr)) for j in range(len(corr))
                ],
            },
            "risk_top": [
                {"row": int(i), "loc": float(row["loc"]),
                 "probability": round(float(row["defect_probability"]), 4)}
                for i, row in top.iterrows()
            ],
        })

    @app.get("/api/preview")
    def api_preview():
        limit = min(int(request.args.get("limit", 20)), 200)
        df = pd.read_csv(CLEAN_CSV).head(limit)
        return jsonify({"columns": list(df.columns), "rows": df.values.tolist()})

    @app.get("/api/metrics")
    def api_metrics():
        df = pd.read_csv(METRICS_CSV)
        return jsonify(df.round(4).to_dict(orient="records"))

    @app.post("/api/upload")
    def api_upload():
        file = request.files.get("file")
        if file is None or file.filename == "":
            return jsonify({"error": "未收到文件"}), 400
        try:
            df = pd.read_csv(io.BytesIO(file.read()))
        except pd.errors.EmptyDataError:
            return jsonify({"error": "空文件"}), 400
        except Exception:
            return jsonify({"error": "文件不是合法 CSV"}), 400
        if df.empty:
            return jsonify({"error": "空文件"}), 400
        meta = predict.load_model()[1]
        required = meta["features"] + [LABEL_COL]
        missing = [c for c in required if c not in df.columns]
        if missing:
            return jsonify({"error": f"缺少列: {missing}"}), 400
        df = df[required]
        try:
            cleaned = preprocess.clean(df)
            split = preprocess.make_split(cleaned)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        cleaned.to_csv(CLEAN_CSV, index=False, encoding="utf-8")
        split.to_csv(SPLIT_INDEX_CSV, index=False, encoding="utf-8")
        return jsonify({
            "ok": True,
            "n_rows": len(cleaned),
            "defect_rate": float(cleaned[LABEL_COL].mean()),
        })

    @app.post("/api/retrain")
    def api_retrain():
        train.main()
        predict._MODEL = None
        predict._META = None
        meta = predict.load_model()[1]
        metrics = pd.read_csv(METRICS_CSV).round(4).to_dict(orient="records")
        return jsonify({"ok": True, "best_model": meta["model_name"], "metrics": metrics})

    @app.post("/api/predict")
    def api_predict():
        features = request.get_json(silent=True)
        if not isinstance(features, dict):
            return jsonify({"error": "请求体必须是特征 JSON 对象"}), 400
        try:
            result = predict.predict_one(features)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        summary = ", ".join(f"{k}={features[k]}" for k in list(features)[:5])
        with get_db() as conn:
            cur = conn.execute(
                "INSERT INTO predictions (created_at, model_name, input_summary, probability, conclusion) "
                "VALUES (?, ?, ?, ?, ?)",
                (datetime.now().isoformat(timespec="seconds"), result["model"],
                 summary, result["probability"], result["conclusion"]),
            )
            result["id"] = cur.lastrowid
        return jsonify(result)

    @app.get("/api/predictions")
    def api_predictions():
        with get_db() as conn:
            rows = conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT 500"
            ).fetchall()
        return jsonify([dict(r) for r in rows])

    @app.get("/api/export")
    def api_export():
        with get_db() as conn:
            rows = conn.execute("SELECT * FROM predictions ORDER BY id").fetchall()
        df = pd.DataFrame([dict(r) for r in rows])
        buf = io.BytesIO()
        df.to_excel(buf, index=False, engine="openpyxl")
        buf.seek(0)
        return send_file(
            buf, as_attachment=True, download_name="predictions.xlsx",
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    return app