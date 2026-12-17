import io

import openpyxl
import pandas as pd
import pytest

from src import quality, report
from src.config import CLEAN_CSV, METRICS_CSV


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(CLEAN_CSV).head(200)


@pytest.fixture(scope="module")
def ranked(data):
    return quality.prioritize(data)


def test_risk_level_boundaries():
    assert quality.risk_level(0.5) == "高风险"
    assert quality.risk_level(0.4999) == "中风险"
    assert quality.risk_level(0.3) == "中风险"
    assert quality.risk_level(0.2999) == "低风险"


def test_percentile_ties_use_middle_rank():
    ref = quality.reference()
    row = ref.iloc[[0]].copy()
    row["locCodeAndComment"] = 0
    pct = quality.percentiles(row)["locCodeAndComment"].iloc[0]
    assert pct < 75


def test_lower_is_riskier_direction():
    ref = quality.reference()
    low, high = ref.iloc[[0]].copy(), ref.iloc[[0]].copy()
    low["l"], high["l"] = ref["l"].min(), ref["l"].max()
    assert quality.percentiles(low)["l"].iloc[0] > quality.percentiles(high)["l"].iloc[0]


def test_explain_small_module_has_no_factors():
    ref = quality.reference()
    tiny = ref.min().to_dict()
    tiny["l"] = ref["l"].max()
    assert quality.explain(tiny) == []


def test_explain_large_module_lists_factors():
    big = quality.reference().max().to_dict()
    big["l"] = 0.0
    factors = quality.explain(big, top_n=5)
    assert len(factors) == 5
    assert {"feature", "name", "value", "median", "percentile"} <= set(factors[0])


def test_prioritize_sorted_and_ranked(ranked, data):
    assert len(ranked) == len(data)
    assert list(ranked["rank"]) == list(range(1, len(data) + 1))
    assert ranked["probability"].is_monotonic_decreasing
    assert set(ranked["risk_level"]) <= set(quality.LEVELS)
    assert "actual" in ranked.columns


def test_prioritize_uses_module_column(data):
    df = data.head(5).copy()
    df.insert(0, "name", list("abcde"))
    assert set(quality.prioritize(df, "name")["module"]) == set("abcde")


def test_coverage_curve_monotonic(ranked):
    curve = quality.coverage(ranked)
    assert curve[0]["actual"] == 0 and curve[-1]["actual"] == 100
    assert curve[-1]["estimated"] == 100
    values = [p["actual"] for p in curve]
    assert values == sorted(values)


def test_summarize_without_label(ranked):
    s = quality.summarize(ranked.drop(columns=["actual"]))
    assert not s["has_label"] and "defect_pct" not in s["high"]
    assert sum(s["counts"].values()) == len(ranked)


def test_conclusions(ranked):
    s = quality.summarize(ranked)
    lines = quality.conclusions(ranked, s)
    assert len(lines) >= 3
    assert str(s["n_modules"]) in lines[0]


def test_excel_reports(ranked):
    s = quality.summarize(ranked)
    wb = openpyxl.load_workbook(report.priority_excel(ranked))
    assert wb.active.max_row == len(ranked) + 1

    metrics = pd.read_csv(METRICS_CSV)
    info = {"model_name": "RandomForest", "test_auc": 0.7, "source": "单元测试"}
    buf = report.report_excel(ranked, s, quality.conclusions(ranked, s), metrics, info)
    wb = openpyxl.load_workbook(io.BytesIO(buf.getvalue()))
    assert wb.sheetnames == ["报告概览", "测试优先级清单", "缺陷覆盖分析", "模型评估指标"]
    assert wb["缺陷覆盖分析"]._charts
