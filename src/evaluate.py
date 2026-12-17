"""指标计算与模型图表。"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .config import FIGURES_DIR, LABEL_COL, ROC_JSON
from .features import cn_name

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
DPI = 300
SCORING = ["roc_auc", "recall", "f1", "accuracy"]


def test_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "test_auc": roc_auc_score(y_true, y_prob),
        "test_recall": recall_score(y_true, y_pred),
        "test_f1": f1_score(y_true, y_pred),
        "test_accuracy": accuracy_score(y_true, y_pred),
    }


def save_roc_data(results: dict, y_test) -> None:
    data = {}
    for name, r in results.items():
        fpr, tpr, _ = roc_curve(y_test, r["y_prob"])
        data[name] = {
            "auc": round(float(r["test"]["test_auc"]), 4),
            "points": [[round(float(a), 4), round(float(b), 4)] for a, b in zip(fpr, tpr)],
        }
    ROC_JSON.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def plot_roc_comparison(results: dict, y_test) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, r in results.items():
        RocCurveDisplay.from_predictions(
            y_test, r["y_prob"], name=name, ax=ax
        )
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("假正率 FPR")
    ax.set_ylabel("真正率 TPR（召回率）")
    ax.set_title("三模型 ROC 曲线对比（测试集）")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_roc_comparison.png", dpi=DPI)
    plt.close(fig)


def plot_confusion_matrix(best_name, best_pipe, X_test, y_test) -> None:
    # 与 test_metrics / predict.py 保持一致的概率阈值规则（≥0.5 判缺陷），
    # 避免 predict() 在概率恰为 0.5 时按平局判负导致图表与 metrics.csv 不一致
    y_pred = (best_pipe.predict_proba(X_test)[:, 1] >= 0.5).astype(int)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, ax=ax, cmap="Blues", colorbar=False,
        display_labels=["无缺陷", "有缺陷"],
    )
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(f"最优模型混淆矩阵：{best_name}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_confusion_matrix.png", dpi=DPI)
    plt.close(fig)


def feature_importance(pipe, feature_names: list) -> pd.Series:
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        values = clf.feature_importances_
    else:
        values = np.abs(clf.coef_[0])
    return pd.Series(values, index=feature_names).sort_values(ascending=False)


def plot_feature_importance(best_name, pipe, feature_names: list) -> None:
    imp = feature_importance(pipe, feature_names).head(10).iloc[::-1]
    labels = [f"{cn_name(f)}（{f}）" for f in imp.index]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(labels, imp.values, color="#4C72B0")
    ax.set_title(f"Top10 特征重要性：{best_name}")
    ax.set_xlabel("重要性")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_feature_importance.png", dpi=DPI)
    plt.close(fig)