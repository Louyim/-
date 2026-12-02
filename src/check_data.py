"""数据完整性检查：python -m src.check_data"""
import sys

from .config import RAW_JM1, LABEL_COL
from .data_io import read_arff


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    df = read_arff(RAW_JM1)
    print(f"文件: {RAW_JM1}")
    print(f"行数: {len(df)}")
    print(f"列数: {len(df.columns)}")
    print(f"列名: {list(df.columns)}")

    print("\n各列缺失率:")
    miss = df.isna().mean().sort_values(ascending=False)
    for col, rate in miss.items():
        print(f"  {col:<22} {rate:.2%}")

    print(f"\n标签分布 ({LABEL_COL}):")
    counts = df[LABEL_COL].value_counts(dropna=False)
    for label, n in counts.items():
        print(f"  {label}: {n} ({n / len(df):.2%})")

    n_dup = df.duplicated().sum()
    print(f"\n完全重复行数: {n_dup}")


if __name__ == "__main__":
    main()