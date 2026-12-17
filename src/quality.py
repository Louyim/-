"""测试质量分析：风险分级、风险原因解释、测试优先级排序与缺陷覆盖分析。"""
import numpy as np
import pandas as pd

from . import predict
from .config import CLEAN_CSV, LABEL_COL, SPLIT_INDEX_CSV
from .features import LOWER_IS_RISKIER, cn_name

HIGH, MEDIUM = 0.5, 0.3
LEVELS = ["高风险", "中风险", "低风险"]
SUGGESTIONS = {
    "高风险": "重点测试：代码评审 + 边界值/异常用例全覆盖，优先安排回归",
    "中风险": "常规测试：覆盖主要功能路径与关键边界",
    "低风险": "基础测试：冒烟测试或抽样检查",
}

_REF = None


def risk_level(prob: float) -> str:
    if prob >= HIGH:
        return "高风险"
    if prob >= MEDIUM:
        return "中风险"
    return "低风险"


def reset_cache() -> None:
    global _REF
    _REF = None


def reference() -> pd.DataFrame:
    """训练集特征作为"正常水平"参照，用于计算某项指标处于什么百分位。"""
    global _REF
    if _REF is None:
        df = pd.read_csv(CLEAN_CSV)
        split = pd.read_csv(SPLIT_INDEX_CSV)
        train_idx = split.loc[split["split"] == "train", "index"]
        _REF = df.loc[train_idx].drop(columns=[LABEL_COL])
    return _REF


def _importance() -> pd.Series:
    from .evaluate import feature_importance
    model, meta = predict.load_model()
    return feature_importance(model, meta["features"])


def percentiles(df: pd.DataFrame) -> pd.DataFrame:
    """每个值在训练集中的百分位（0-100），已按风险方向统一：越大越危险。"""
    ref = reference()
    out = pd.DataFrame(index=df.index)
    for f in ref.columns:
        sorted_ref = np.sort(ref[f].to_numpy())
        values = df[f].to_numpy(dtype=float)
        # 取并列值的中间排名，避免大量 0 值时 0 被算成高百分位
        rank = (np.searchsorted(sorted_ref, values, side="left")
                + np.searchsorted(sorted_ref, values, side="right")) / 2
        pct = rank / len(sorted_ref) * 100
        out[f] = 100 - pct if f in LOWER_IS_RISKIER else pct
    return out


def explain(features: dict, top_n: int = 5) -> list:
    """找出偏高（超过训练集 75% 模块）的指标，按模型特征重要性排序。"""
    ref = reference()
    row = pd.DataFrame([{f: float(features[f]) for f in ref.columns}])
    pct = percentiles(row).iloc[0]
    imp = _importance()
    factors = []
    for f in imp.index:
        if pct[f] >= 75:
            factors.append({
                "feature": f,
                "name": cn_name(f),
                "value": float(row[f].iloc[0]),
                "median": float(ref[f].median()),
                "percentile": round(float(pct[f]), 1),
                "lower_is_riskier": f in LOWER_IS_RISKIER,
            })
        if len(factors) >= top_n:
            break
    return factors


def reasons_text(df: pd.DataFrame, top_n: int = 3) -> pd.Series:
    pct = percentiles(df)
    order = list(_importance().index)
    texts = []
    for _, row in pct[order].iterrows():
        names = [cn_name(f) for f in order if row[f] >= 75][:top_n]
        texts.append("、".join(names) + "偏高" if names else "各项指标处于常规水平")
    return pd.Series(texts, index=df.index)


def prioritize(df: pd.DataFrame, module_col: str | None = None) -> pd.DataFrame:
    """批量预测并按缺陷概率从高到低排序，返回测试优先级清单。"""
    df = df.reset_index(drop=True)
    batch = predict.predict_batch(df)
    out = pd.DataFrame({
        "module": df[module_col].astype(str) if module_col else [f"模块{i + 1}" for i in range(len(df))],
        "loc": df["loc"].astype(float),
        "probability": batch["defect_probability"].round(4),
    }, index=df.index)
    out["risk_level"] = out["probability"].map(risk_level)
    out["reasons"] = reasons_text(df)
    if LABEL_COL in df.columns:
        out["actual"] = df[LABEL_COL].astype(int)
    out = out.sort_values(["probability", "loc"], ascending=[False, False]).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out


def coverage(ranked: pd.DataFrame, steps: int = 20) -> list:
    """按排名测试前 x% 模块时，能覆盖多少缺陷、占多少代码量。

    有真实标签时给出实际覆盖率；没有时用预测概率之和作估计。
    """
    n = len(ranked)
    cum_prob = ranked["probability"].cumsum() / ranked["probability"].sum()
    cum_loc = ranked["loc"].cumsum() / max(ranked["loc"].sum(), 1e-9)
    has_label = "actual" in ranked.columns and ranked["actual"].sum() > 0
    if has_label:
        cum_actual = ranked["actual"].cumsum() / ranked["actual"].sum()
    points = []
    for k in range(steps + 1):
        pct = k / steps
        m = int(round(n * pct))
        point = {
            "module_pct": round(pct * 100, 1),
            "n_modules": m,
            "estimated": round(float(cum_prob.iloc[m - 1]) * 100, 1) if m else 0.0,
            "loc_pct": round(float(cum_loc.iloc[m - 1]) * 100, 1) if m else 0.0,
        }
        if has_label:
            point["actual"] = round(float(cum_actual.iloc[m - 1]) * 100, 1) if m else 0.0
        points.append(point)
    return points


def summarize(ranked: pd.DataFrame) -> dict:
    counts = ranked["risk_level"].value_counts()
    curve = coverage(ranked)
    has_label = "actual" in curve[0]
    top20 = next(p for p in curve if p["module_pct"] == 20.0)
    key = "actual" if has_label else "estimated"
    n_high = int(counts.get("高风险", 0))
    high_part = ranked[ranked["risk_level"] == "高风险"]
    summary = {
        "n_modules": len(ranked),
        "counts": {lv: int(counts.get(lv, 0)) for lv in LEVELS},
        "avg_probability": round(float(ranked["probability"].mean()), 4),
        "has_label": has_label,
        "curve": curve,
        "top20": {
            "n_modules": top20["n_modules"],
            "defect_pct": top20[key],
            "loc_pct": top20["loc_pct"],
            "lift": round(top20[key] / 20, 2),
        },
        "high": {
            "n_modules": n_high,
            "module_pct": round(n_high / len(ranked) * 100, 1),
            "loc_pct": round(float(high_part["loc"].sum() / max(ranked["loc"].sum(), 1e-9)) * 100, 1),
        },
    }
    if has_label:
        summary["n_actual_defects"] = int(ranked["actual"].sum())
        summary["high"]["defect_pct"] = round(
            float(high_part["actual"].sum() / ranked["actual"].sum()) * 100, 1)
    return summary


def factor_counts(ranked: pd.DataFrame, level: str = "高风险") -> list:
    """统计某风险等级模块中，各风险因素出现的次数。"""
    counts = {}
    for text in ranked.loc[ranked["risk_level"] == level, "reasons"]:
        if not text.endswith("偏高"):
            continue
        for name in text[:-2].split("、"):
            counts[name] = counts.get(name, 0) + 1
    return sorted(counts.items(), key=lambda kv: -kv[1])


def conclusions(ranked: pd.DataFrame, summary: dict) -> list:
    n = summary["n_modules"]
    c = summary["counts"]
    t = summary["top20"]
    basis = "按真实缺陷标签统计" if summary["has_label"] else "按模型预测概率估计"
    lines = [
        f"本次共分析 {n} 个模块：高风险 {c['高风险']} 个（{c['高风险'] / n:.1%}），"
        f"中风险 {c['中风险']} 个，低风险 {c['低风险']} 个，平均缺陷概率 {summary['avg_probability']:.1%}。",
        f"按风险从高到低排序后，优先测试前 20%（{t['n_modules']} 个）模块，可覆盖约 {t['defect_pct']}% 的缺陷"
        f"（{basis}），是随机抽测（约 20%）的 {t['lift']} 倍；这些模块约占总代码量的 {t['loc_pct']}%。",
    ]
    if summary["has_label"]:
        h = summary["high"]
        lines.append(
            f"高风险模块共 {h['n_modules']} 个，占模块总数的 {h['module_pct']}%，"
            f"集中了 {h['defect_pct']}% 的实际缺陷。")
    top = factor_counts(ranked)[:3]
    if top:
        desc = "、".join(f"{name}（{cnt} 个）" for name, cnt in top)
        lines.append(f"高风险模块中最常见的风险因素：{desc}，建议在代码评审中重点关注这些指标。")
    lines.append(
        "测试资源有限时，建议按优先级清单从上往下安排测试，高风险模块安排代码评审与回归测试，"
        "低风险模块以冒烟测试为主。")
    return lines
