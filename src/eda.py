"""探索分析：python -m src.eda，产出 5 张 300dpi 图到 results/figures/"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import CLEAN_CSV, FIGURES_DIR, LABEL_COL, RAW_JM1
from .data_io import read_arff

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
DPI = 300


def fig_class_distribution(df: pd.DataFrame) -> None:
    counts = df[LABEL_COL].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["无缺陷 (0)", "有缺陷 (1)"], counts.values, color=["#4C72B0", "#C44E52"])
    for bar, n in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{n}\n({n / len(df):.1%})", ha="center", va="bottom")
    ax.set_title("JM1 类别分布（清洗后）")
    ax.set_ylabel("模块数")
    ax.set_ylim(0, counts.max() * 1.2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_class_distribution.png", dpi=DPI)
    plt.close(fig)


def fig_missing_rate() -> None:
    raw = read_arff(RAW_JM1)
    miss = raw.isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(miss.index, miss.values * 100, color="#DD8452")
    ax.set_title("原始数据各特征缺失率")
    ax.set_ylabel("缺失率 (%)")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_missing_rate.png", dpi=DPI)
    plt.close(fig)


def fig_correlation_heatmap(df: pd.DataFrame) -> None:
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap="RdBu_r", center=0, square=True,
                cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("特征相关性热力图（含标签 defects）")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_correlation_heatmap.png", dpi=DPI)
    plt.close(fig)


def top_features(df: pd.DataFrame, k: int = 10) -> list:
    corr = df.corr(numeric_only=True)[LABEL_COL].drop(LABEL_COL).abs()
    return list(corr.sort_values(ascending=False).head(k).index)


def fig_top10_boxplots(df: pd.DataFrame) -> None:
    feats = top_features(df)
    fig, axes = plt.subplots(2, 5, figsize=(18, 7))
    for ax, feat in zip(axes.ravel(), feats):
        sns.boxplot(x=df[LABEL_COL], y=df[feat], ax=ax,
                    hue=df[LABEL_COL], palette=["#4C72B0", "#C44E52"], legend=False)
        if df[feat].min() > 0:
            ax.set_yscale("log")
        ax.set_title(feat)
        ax.set_xlabel("defects")
    fig.suptitle("Top10 特征（按与缺陷的相关性）箱线图", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_top10_boxplots.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def fig_defect_density(df: pd.DataFrame) -> None:
    # JM1 无模块分组字段，以 LOC 分位区间近似“模块规模档”，统计各档缺陷密度
    tmp = df.copy()
    tmp["loc_bin"] = pd.qcut(tmp["loc"], q=10, duplicates="drop")
    grouped = tmp.groupby("loc_bin", observed=True)[LABEL_COL].agg(["mean", "count"])
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [f"[{iv.left:.0f}, {iv.right:.0f}]" for iv in grouped.index]
    ax.bar(labels, grouped["mean"] * 100, color="#55A868")
    ax.set_title("不同代码规模（LOC）区间的缺陷密度")
    ax.set_xlabel("LOC 区间（十分位）")
    ax.set_ylabel("缺陷率 (%)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_defect_density.png", dpi=DPI)
    plt.close(fig)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CLEAN_CSV)
    fig_class_distribution(df)
    fig_missing_rate()
    fig_correlation_heatmap(df)
    fig_top10_boxplots(df)
    fig_defect_density(df)
    for p in sorted(FIGURES_DIR.glob("*.png")):
        print(f"已生成: {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()