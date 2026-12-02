"""清洗与切分：python -m src.preprocess

流程：中位数填充 → 矛盾样本多数投票 → 去重 → 标签 0/1 → 分层 8:2 切分。
输出 data/processed/clean.csv 与 split_index.csv。
"""
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    CLEAN_CSV,
    LABEL_COL,
    PROCESSED_DIR,
    RAW_JM1,
    SEED,
    SPLIT_INDEX_CSV,
    TEST_SIZE,
)
from .data_io import read_arff


def clean(df: pd.DataFrame) -> pd.DataFrame:
    feature_cols = [c for c in df.columns if c != LABEL_COL]
    df = df.copy()
    df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())

    # 矛盾样本先于去重处理：多数投票需统计重复副本，去重后冲突组必为平局
    n0 = len(df)
    grouped = df.groupby(feature_cols, sort=False)[LABEL_COL]
    nunique = grouped.transform("nunique")
    conflict_mask = nunique > 1
    if conflict_mask.any():
        majority = grouped.transform(lambda s: s.mode().iloc[0] if len(s.mode()) == 1 else None)
        keep = ~conflict_mask | majority.notna()
        df = df[keep].copy()
        df[LABEL_COL] = df[LABEL_COL].where(~conflict_mask[keep], majority[keep])
    n_conflict = n0 - len(df)

    n1 = len(df)
    df = df.drop_duplicates()
    n_dedup = n1 - len(df)

    df[LABEL_COL] = _normalize_labels(df[LABEL_COL])
    df = df.reset_index(drop=True)
    print(f"去重删除 {n_dedup} 行；矛盾样本处理删除 {n_conflict} 行；剩余 {len(df)} 行")
    return df


def _normalize_labels(s: pd.Series) -> pd.Series:
    if not pd.api.types.is_numeric_dtype(s):
        mapped = s.astype(str).str.strip().str.lower().map({"true": 1, "false": 0})
        if mapped.isna().any():
            raise ValueError("标签列只接受 true/false 或 0/1")
        return mapped.astype(int)
    values = pd.to_numeric(s, errors="coerce")
    if values.isna().any() or not values.isin([0, 1]).all():
        raise ValueError("标签列只接受 true/false 或 0/1")
    return values.astype(int)


def make_split(df: pd.DataFrame) -> pd.DataFrame:
    train_idx, test_idx = train_test_split(
        df.index, test_size=TEST_SIZE, stratify=df[LABEL_COL], random_state=SEED
    )
    return pd.DataFrame(
        {"index": list(train_idx) + list(test_idx),
         "split": ["train"] * len(train_idx) + ["test"] * len(test_idx)}
    ).sort_values("index")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df = clean(read_arff(RAW_JM1))
    df.to_csv(CLEAN_CSV, index=False, encoding="utf-8")

    split = make_split(df)
    split.to_csv(SPLIT_INDEX_CSV, index=False, encoding="utf-8")

    train_idx = split.loc[split["split"] == "train", "index"]
    test_idx = split.loc[split["split"] == "test", "index"]
    train_ratio = df.loc[train_idx, LABEL_COL].mean()
    test_ratio = df.loc[test_idx, LABEL_COL].mean()
    print(f"训练集 {len(train_idx)} 行，缺陷比例 {train_ratio:.4f}")
    print(f"测试集 {len(test_idx)} 行，缺陷比例 {test_ratio:.4f}")
    print(f"已保存: {CLEAN_CSV}")
    print(f"已保存: {SPLIT_INDEX_CSV}")


if __name__ == "__main__":
    main()