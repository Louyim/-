"""ARFF 读取：解析 @attribute 与 @data，'?' 视为缺失。"""
import pandas as pd


def read_arff(path) -> pd.DataFrame:
    columns = []
    data_rows = []
    in_data = False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            low = line.lower()
            if low.startswith("@attribute"):
                parts = line.split(None, 2)
                name = parts[1].strip("'\"")
                columns.append(name)
            elif low == "@data":
                in_data = True
            elif in_data:
                data_rows.append(line.split(","))
    df = pd.DataFrame(data_rows, columns=columns)
    df = df.replace("?", pd.NA)
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except (ValueError, TypeError):
            pass
    return df