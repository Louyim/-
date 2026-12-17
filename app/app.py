"""Flask 后端：flask --app app.app run --port 5000"""
import io
import json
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

from src import predict, preprocess, quality, report, train
from src.config import (
    BASE_DIR,
    CLEAN_CSV,
    FIGURES_DIR,
    LABEL_COL,
    METRICS_CSV,
    ROC_JSON,
    SPLIT_INDEX_CSV,
)
from src.evaluate import feature_importance
from src.features import FEATURE_INFO, cn_name, grouped

DB_PATH = BASE_DIR / "instance" / "predictions.db"
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
MODULE_COL_CANDIDATES = ["module", "module_name", "name", "模块", "模块名", "模块名称", "file", "文件"]

# 最近一次批量分析的结果，供报告页与导出使用（单机演示系统，进程内保存即可）
_LAST_BATCH = {}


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
        cols = {r[1] for r in conn.execute("PRAGMA table_info(predictions)")}
        if "risk_level" not in cols:
            conn.execute("ALTER TABLE predictions ADD COLUMN risk_level TEXT")


def test_set() -> pd.DataFrame:
    df = pd.read_csv(CLEAN_CSV)
    split = pd.read_csv(SPLIT_INDEX_CSV)
    test = df.loc[split.loc[split["split"] == "test", "index"]].copy()
    test.insert(0, "module", [f"JM1-{i}" for i in test.index])
    return test


def model_info() -> dict:
    meta = predict.load_model()[1]
    return {
        "model_name": meta["model_name"],
        "test_auc": meta["test_metrics"]["test_auc"],
        "trained_at": meta["trained_at"].replace("T", " "),
        "threshold": meta.get("threshold", 0.5),
    }


def read_upload():
    """读取上传的 CSV，返回 (DataFrame, None) 或 (None, (错误响应, 状态码))。"""
    file = request.files.get("file")
    if file is None or file.filename == "":
        return None, (jsonify({"error": "未收到文件"}), 400)
    raw = file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except pd.errors.EmptyDataError:
        return None, (jsonify({"error": "空文件"}), 400)
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding="gbk")
        except Exception:
            return None, (jsonify({"error": "文件不是合法 CSV"}), 400)
    except Exception:
        return None, (jsonify({"error": "文件不是合法 CSV"}), 400)
    if df.empty:
        return None, (jsonify({"error": "空文件"}), 400)
    return df, None


def run_batch(df: pd.DataFrame, source: str) -> dict:
    features = predict.load_model()[1]["features"]
    module_col = next((c for c in MODULE_COL_CANDIDATES if c in df.columns), None)
    keep = features + ([LABEL_COL] if LABEL_COL in df.columns else [])
    data = df[keep].copy()
    for f in features:
        data[f] = pd.to_numeric(data[f], errors="coerce")
    bad = data[features].isna().any(axis=1)
    if module_col:
        data.insert(0, module_col, df[module_col])
    data = data[~bad]
    if data.empty:
        raise ValueError("没有可用的数据行（特征列需全部为数值）")
    if LABEL_COL in data.columns:
        try:
            data[LABEL_COL] = preprocess._normalize_labels(data[LABEL_COL])
        except ValueError:
            data = data.drop(columns=[LABEL_COL])

    ranked = quality.prioritize(data, module_col)
    summary = quality.summarize(ranked)
    lines = quality.conclusions(ranked, summary)
    _LAST_BATCH.clear()
    _LAST_BATCH.update({
        "ranked": ranked, "summary": summary, "lines": lines, "source": source,
        "skipped": int(bad.sum()), "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    return batch_payload()


def batch_payload(limit: int = 500) -> dict:
    ranked = _LAST_BATCH["ranked"]
    return {
        "source": _LAST_BATCH["source"],
        "created_at": _LAST_BATCH["created_at"],
        "skipped": _LAST_BATCH["skipped"],
        "summary": _LAST_BATCH["summary"],
        "conclusions": _LAST_BATCH["lines"],
        "factors": quality.factor_counts(ranked)[:8],
        "rows": ranked.head(limit).to_dict(orient="records"),
        "truncated": len(ranked) > limit,
    }


def ensure_batch() -> None:
    if not _LAST_BATCH:
        run_batch(test_set(), "JM1 测试集（系统内置）")


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
    init_db()

    @app.context_processor
    def inject_globals():
        return {"model": model_info()}

    # ---------- 页面 ----------
    @app.get("/")
    def index():
        df = pd.read_csv(CLEAN_CSV)
        with get_db() as conn:
            n_pred = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        stats = {
            "n_rows": len(df),
            "defect_rate": df[LABEL_COL].mean(),
            "n_pred": n_pred,
        }
        return render_template("index.html", stats=stats, active="index")

    @app.get("/data")
    def data_page():
        return render_template("data.html", active="data",
                               features=predict.load_model()[1]["features"])

    @app.get("/analysis")
    def analysis_page():
        return render_template("analysis.html", active="analysis")

    @app.get("/models")
    def models_page():
        return render_template("models.html", active="models")

    @app.get("/predict")
    def predict_page():
        meta = predict.load_model()[1]
        return render_template("predict.html", groups=grouped(meta["features"]), active="predict")

    @app.get("/batch")
    def batch_page():
        return render_template("batch.html", active="batch")

    @app.get("/report")
    def report_page():
        ensure_batch()
        metrics = pd.read_csv(METRICS_CSV).to_dict(orient="records")
        return render_template("report.html", active="report", batch=batch_payload(limit=20),
                               metrics=metrics, suggestions=quality.SUGGESTIONS)

    @app.get("/figures/<path:name>")
    def figures(name):
        return send_from_directory(FIGURES_DIR, name)

    # ---------- 数据与分析 API ----------
    @app.get("/api/dashboard")
    def api_dashboard():
        ensure_batch()
        summary = _LAST_BATCH["summary"]
        with get_db() as conn:
            recent = [dict(r) for r in conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT 6").fetchall()]
            trend = [dict(r) for r in conn.execute(
                "SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS n, "
                "SUM(CASE WHEN probability >= 0.5 THEN 1 ELSE 0 END) AS high "
                "FROM predictions GROUP BY day ORDER BY day DESC LIMIT 14").fetchall()]
        metrics = pd.read_csv(METRICS_CSV)
        model, meta = predict.load_model()
        imp = feature_importance(model, meta["features"]).head(8)
        return jsonify({
            "batch_source": _LAST_BATCH["source"],
            "risk_counts": summary["counts"],
            "top20": summary["top20"],
            "top_modules": _LAST_BATCH["ranked"].head(8).to_dict(orient="records"),
            "metrics": metrics[["model", "test_auc", "test_recall", "test_f1"]].round(4).to_dict(orient="records"),
            "importance": [{"feature": f, "name": cn_name(f), "value": round(float(v), 4)} for f, v in imp.items()],
            "recent": recent,
            "trend": list(reversed(trend)),
        })

    @app.get("/api/overview")
    def api_overview():
        df = pd.read_csv(CLEAN_CSV)
        corr = df.corr(numeric_only=True).round(3)
        test = test_set()
        test["level"] = predict.predict_batch(test)["defect_probability"].map(quality.risk_level)
        by_level = test.groupby("level")[LABEL_COL].agg(["count", "mean"])
        groups = df.groupby(LABEL_COL).median()
        compare = [
            {"feature": f, "name": cn_name(f),
             "normal": round(float(groups.loc[0, f]), 2), "defect": round(float(groups.loc[1, f]), 2)}
            for f in ["loc", "v(g)", "ev(g)", "iv(g)", "branchCount", "uniq_Op", "uniq_Opnd"]
        ]
        bins = pd.qcut(df["loc"], q=10, duplicates="drop")
        density = df.groupby(bins, observed=True)[LABEL_COL].agg(["mean", "count"])
        return jsonify({
            "n_rows": len(df),
            "defect_rate": float(df[LABEL_COL].mean()),
            "class_dist": {
                "normal": int((df[LABEL_COL] == 0).sum()),
                "defect": int((df[LABEL_COL] == 1).sum()),
            },
            "corr": {
                "labels": list(corr.columns),
                "names": [cn_name(c) if c != LABEL_COL else "是否缺陷" for c in corr.columns],
                "values": [
                    [i, j, float(corr.iloc[i, j])]
                    for i in range(len(corr)) for j in range(len(corr))
                ],
            },
            "compare": compare,
            "density": [
                {"range": f"{int(iv.left) + 1}-{int(iv.right)}", "rate": round(float(r["mean"]), 4),
                 "count": int(r["count"])}
                for iv, r in density.iterrows()
            ],
            "level_stats": [
                {"level": lv, "count": int(by_level.loc[lv, "count"]) if lv in by_level.index else 0,
                 "defect_rate": round(float(by_level.loc[lv, "mean"]), 4) if lv in by_level.index else 0.0}
                for lv in quality.LEVELS
            ],
        })

    @app.get("/api/preview")
    def api_preview():
        limit = min(int(request.args.get("limit", 20)), 200)
        df = pd.read_csv(CLEAN_CSV)
        head = df.head(limit)
        return jsonify({
            "columns": list(head.columns),
            "names": [cn_name(c) if c != LABEL_COL else "是否缺陷" for c in head.columns],
            "rows": head.values.tolist(),
            "total": len(df),
        })

    @app.get("/api/data-summary")
    def api_data_summary():
        df = pd.read_csv(CLEAN_CSV)
        split = pd.read_csv(SPLIT_INDEX_CSV)
        desc = df.drop(columns=[LABEL_COL]).describe().T
        return jsonify({
            "n_rows": len(df),
            "n_features": df.shape[1] - 1,
            "defect_rate": float(df[LABEL_COL].mean()),
            "n_train": int((split["split"] == "train").sum()),
            "n_test": int((split["split"] == "test").sum()),
            "stats": [
                {"feature": f, "name": cn_name(f), "group": FEATURE_INFO[f][1],
                 "min": round(float(r["min"]), 2), "median": round(float(r["50%"]), 2),
                 "mean": round(float(r["mean"]), 2), "max": round(float(r["max"]), 2)}
                for f, r in desc.iterrows()
            ],
        })

    @app.get("/api/metrics")
    def api_metrics():
        df = pd.read_csv(METRICS_CSV)
        return jsonify(df.round(4).to_dict(orient="records"))

    @app.get("/api/model-detail")
    def api_model_detail():
        model, meta = predict.load_model()
        test = test_set()
        probs = predict.predict_batch(test)["defect_probability"].to_numpy()
        y = test[LABEL_COL].to_numpy()
        pred = (probs >= meta.get("threshold", 0.5)).astype(int)
        imp = feature_importance(model, meta["features"]).head(10)
        roc = json.loads(ROC_JSON.read_text(encoding="utf-8")) if ROC_JSON.exists() else {}
        return jsonify({
            "best_model": meta["model_name"],
            "trained_at": meta["trained_at"].replace("T", " "),
            "roc": roc,
            "confusion": {
                "tn": int(((y == 0) & (pred == 0)).sum()), "fp": int(((y == 0) & (pred == 1)).sum()),
                "fn": int(((y == 1) & (pred == 0)).sum()), "tp": int(((y == 1) & (pred == 1)).sum()),
            },
            "importance": [{"feature": f, "name": cn_name(f), "value": round(float(v), 4)} for f, v in imp.items()],
        })

    @app.post("/api/upload")
    def api_upload():
        df, err = read_upload()
        if err:
            return err
        meta = predict.load_model()[1]
        required = meta["features"] + [LABEL_COL]
        missing = [c for c in required if c not in df.columns]
        if missing:
            return jsonify({"error": f"缺少列：{'、'.join(missing)}"}), 400
        df = df[required]
        try:
            cleaned = preprocess.clean(df)
            split = preprocess.make_split(cleaned)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        cleaned.to_csv(CLEAN_CSV, index=False, encoding="utf-8")
        split.to_csv(SPLIT_INDEX_CSV, index=False, encoding="utf-8")
        quality.reset_cache()
        _LAST_BATCH.clear()
        return jsonify({
            "ok": True,
            "n_raw": len(df),
            "n_rows": len(cleaned),
            "n_removed": len(df) - len(cleaned),
            "defect_rate": float(cleaned[LABEL_COL].mean()),
        })

    @app.post("/api/retrain")
    def api_retrain():
        train.main()
        predict._MODEL = None
        predict._META = None
        quality.reset_cache()
        _LAST_BATCH.clear()
        meta = predict.load_model()[1]
        metrics = pd.read_csv(METRICS_CSV).round(4).to_dict(orient="records")
        return jsonify({"ok": True, "best_model": meta["model_name"], "metrics": metrics})

    # ---------- 预测 API ----------
    @app.post("/api/predict")
    def api_predict():
        features = request.get_json(silent=True)
        if not isinstance(features, dict):
            return jsonify({"error": "请求体必须是特征 JSON 对象"}), 400
        try:
            result = predict.predict_one(features)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        result["factors"] = quality.explain(features)
        result["suggestion"] = quality.SUGGESTIONS[result["risk_level"]]
        summary = ", ".join(f"{k}={features[k]}" for k in list(features)[:5])
        with get_db() as conn:
            cur = conn.execute(
                "INSERT INTO predictions (created_at, model_name, input_summary, probability, conclusion, risk_level) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), result["model"],
                 summary, result["probability"], result["conclusion"], result["risk_level"]),
            )
            result["id"] = cur.lastrowid
        return jsonify(result)

    @app.get("/api/sample")
    def api_sample():
        """从测试集取一个示例模块：kind=high/low/random。"""
        kind = request.args.get("kind", "random")
        test = test_set()
        probs = predict.predict_batch(test)["defect_probability"]
        if kind == "high":
            pool = test[probs >= 0.7]
        elif kind == "low":
            pool = test[probs < 0.2]
        else:
            pool = test
        row = pool.sample(n=1).iloc[0]
        features = predict.load_model()[1]["features"]
        return jsonify({"module": row["module"], "features": {f: float(row[f]) for f in features}})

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
        return send_file(buf, as_attachment=True, download_name="predictions.xlsx", mimetype=XLSX_MIME)

    # ---------- 批量预测与测试质量报告 API ----------
    @app.post("/api/batch")
    def api_batch():
        df, err = read_upload()
        if err:
            return err
        features = predict.load_model()[1]["features"]
        missing = [c for c in features if c not in df.columns]
        if missing:
            return jsonify({"error": f"缺少特征列：{'、'.join(missing)}"}), 400
        try:
            payload = run_batch(df, request.files["file"].filename)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        return jsonify(payload)

    @app.post("/api/batch/demo")
    def api_batch_demo():
        return jsonify(run_batch(test_set(), "JM1 测试集（系统内置）"))

    @app.get("/api/batch/latest")
    def api_batch_latest():
        ensure_batch()
        return jsonify(batch_payload())

    @app.get("/api/batch/template")
    def api_batch_template():
        features = predict.load_model()[1]["features"]
        sample = test_set().head(5)[["module"] + features]
        buf = io.BytesIO(sample.to_csv(index=False).encode("utf-8-sig"))
        return send_file(buf, as_attachment=True, download_name="batch_template.csv", mimetype="text/csv")

    @app.get("/api/batch/export")
    def api_batch_export():
        ensure_batch()
        buf = report.priority_excel(_LAST_BATCH["ranked"])
        return send_file(buf, as_attachment=True, download_name="测试优先级清单.xlsx", mimetype=XLSX_MIME)

    @app.get("/api/report/export")
    def api_report_export():
        ensure_batch()
        info = model_info()
        info["source"] = _LAST_BATCH["source"]
        buf = report.report_excel(
            _LAST_BATCH["ranked"], _LAST_BATCH["summary"], _LAST_BATCH["lines"],
            pd.read_csv(METRICS_CSV), info,
        )
        return send_file(buf, as_attachment=True, download_name="测试质量分析报告.xlsx", mimetype=XLSX_MIME)

    return app
