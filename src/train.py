"""训练与交叉验证：python -m src.train

三模型（LR/RF/XGBoost）× 5 折 StratifiedKFold；
SMOTE 与 StandardScaler 封装在 imblearn Pipeline 内，只在 fit（训练折）生效。
"""
import json
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import (
    CLEAN_CSV,
    LABEL_COL,
    METRICS_CSV,
    MODELS_DIR,
    N_FOLDS,
    SEED,
    SPLIT_INDEX_CSV,
)
from .evaluate import (
    SCORING,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_comparison,
    save_roc_data,
    test_metrics,
)


def build_pipelines() -> dict:
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=SEED)),
            ("clf", LogisticRegression(
                class_weight="balanced", max_iter=2000, random_state=SEED)),
        ]),
        "RandomForest": Pipeline([
            ("smote", SMOTE(random_state=SEED)),
            ("clf", RandomForestClassifier(random_state=SEED, n_jobs=-1)),
        ]),
        "XGBoost": Pipeline([
            ("smote", SMOTE(random_state=SEED)),
            ("clf", XGBClassifier(
                random_state=SEED, n_jobs=-1, eval_metric="logloss")),
        ]),
    }


def load_split():
    df = pd.read_csv(CLEAN_CSV)
    split = pd.read_csv(SPLIT_INDEX_CSV)
    train_idx = split.loc[split["split"] == "train", "index"]
    test_idx = split.loc[split["split"] == "test", "index"]
    feature_cols = [c for c in df.columns if c != LABEL_COL]
    X = df[feature_cols]
    y = df[LABEL_COL]
    return (X.loc[train_idx], X.loc[test_idx],
            y.loc[train_idx], y.loc[test_idx], feature_cols)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test, feature_cols = load_split()
    print(f"训练集 {len(X_train)}，测试集 {len(X_test)}，特征 {len(feature_cols)} 个")

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    rows, results, pipes = [], {}, {}
    for name, pipe in build_pipelines().items():
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=1
        )
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        tm = test_metrics(y_test, y_prob)
        row = {"model": name}
        for metric in SCORING:
            key = f"test_{metric}" if metric != "roc_auc" else "test_auc"
            row[f"cv_{metric}_mean"] = scores[f"test_{metric}"].mean()
            row[f"cv_{metric}_std"] = scores[f"test_{metric}"].std()
        row.update(tm)
        rows.append(row)
        results[name] = {"pipe": pipe, "y_prob": y_prob, "test": tm}
        pipes[name] = pipe
        print(f"{name}: CV AUC={row['cv_roc_auc_mean']:.4f}±{row['cv_roc_auc_std']:.4f} "
              f"| 测试 AUC={tm['test_auc']:.4f} Recall={tm['test_recall']:.4f} "
              f"F1={tm['test_f1']:.4f} Acc={tm['test_accuracy']:.4f}")

    metrics = pd.DataFrame(rows)
    metrics.to_csv(METRICS_CSV, index=False, encoding="utf-8")

    best_name = metrics.loc[metrics["cv_roc_auc_mean"].idxmax(), "model"]
    best_pipe = pipes[best_name]
    print(f"\n最优模型（按 CV AUC）: {best_name}")

    save_roc_data(results, y_test)
    plot_roc_comparison(results, y_test)
    plot_confusion_matrix(best_name, best_pipe, X_test, y_test)
    plot_feature_importance(best_name, best_pipe, feature_cols)

    model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(best_pipe, model_path)
    meta = {
        "model_name": best_name,
        "features": feature_cols,
        "threshold": 0.5,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "test_metrics": results[best_name]["test"],
    }
    (MODELS_DIR / "model_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"已保存: {model_path}")
    print(f"已保存: {METRICS_CSV}")


if __name__ == "__main__":
    main()