"""单条/批量预测：python -m src.predict --json '{"loc": 10, ...}'

也可作为模块被 Flask 调用：predict_one(features) -> dict
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd

from .config import MODELS_DIR

_MODEL = None
_META = None


def load_model():
    global _MODEL, _META
    if _MODEL is None:
        _MODEL = joblib.load(MODELS_DIR / "best_model.joblib")
        _META = json.loads(
            (MODELS_DIR / "model_meta.json").read_text(encoding="utf-8")
        )
    return _MODEL, _META


def predict_one(features: dict) -> dict:
    model, meta = load_model()
    missing = [f for f in meta["features"] if f not in features]
    if missing:
        raise ValueError(f"缺少特征: {missing}")
    row = []
    for f in meta["features"]:
        try:
            row.append(float(features[f]))
        except (TypeError, ValueError):
            raise ValueError(f"特征 {f} 的值非法: {features[f]!r}")
    X = pd.DataFrame([row], columns=meta["features"])
    prob = float(model.predict_proba(X)[0, 1])
    threshold = meta.get("threshold", 0.5)
    from .quality import risk_level
    level = risk_level(prob)
    pred = int(prob >= threshold)
    return {
        "model": meta["model_name"],
        "probability": round(prob, 6),
        "prediction": pred,
        "risk_level": level,
        "conclusion": f"{level}（判定{'有' if pred else '无'}缺陷）",
    }


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    model, meta = load_model()
    probs = model.predict_proba(df[meta["features"]])[:, 1]
    out = df.copy()
    out["defect_probability"] = probs
    out["prediction"] = (probs >= meta.get("threshold", 0.5)).astype(int)
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="缺陷预测")
    parser.add_argument("--json", help="单条特征 JSON 字符串")
    parser.add_argument("--csv", help="批量预测 CSV 文件路径")
    args = parser.parse_args()
    if args.json:
        print(json.dumps(predict_one(json.loads(args.json)), ensure_ascii=False, indent=2))
    elif args.csv:
        out = predict_batch(pd.read_csv(args.csv))
        print(out.to_string(index=False))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()