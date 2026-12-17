"""测试质量分析报告与优先级清单的 Excel 导出。"""
import io
from datetime import datetime

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from .quality import SUGGESTIONS

HEADER_FILL = PatternFill("solid", fgColor="1E3A5F")
HEADER_FONT = Font(bold=True, color="FFFFFF")
LEVEL_FILLS = {
    "高风险": PatternFill("solid", fgColor="FDE2E2"),
    "中风险": PatternFill("solid", fgColor="FEF3C7"),
    "低风险": PatternFill("solid", fgColor="DCFCE7"),
}
THIN = Side(style="thin", color="D0D7DE")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

PRIORITY_COLUMNS = [
    ("rank", "测试优先级", 10), ("module", "模块", 18), ("loc", "代码行数", 10),
    ("probability", "缺陷概率", 10), ("risk_level", "风险等级", 10),
    ("reasons", "主要风险因素", 46), ("actual", "实际是否有缺陷", 14),
]
METRIC_COLUMNS = [
    ("model", "模型"), ("cv_roc_auc_mean", "交叉验证 AUC"), ("cv_recall_mean", "交叉验证召回率"),
    ("cv_f1_mean", "交叉验证 F1"), ("cv_accuracy_mean", "交叉验证准确率"), ("test_auc", "测试集 AUC"),
    ("test_recall", "测试集召回率"), ("test_f1", "测试集 F1"), ("test_accuracy", "测试集准确率"),
]


def _header(ws, row: int, titles: list) -> None:
    for col, title in enumerate(titles, start=1):
        cell = ws.cell(row=row, column=col, value=title)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER


def _priority_sheet(wb: Workbook, ranked: pd.DataFrame) -> None:
    ws = wb.create_sheet("测试优先级清单")
    cols = [c for c in PRIORITY_COLUMNS if c[0] in ranked.columns]
    _header(ws, 1, [c[1] for c in cols])
    for r, row in enumerate(ranked.itertuples(index=False), start=2):
        values = row._asdict()
        for c, (key, _, _) in enumerate(cols, start=1):
            value = values[key]
            if key == "actual":
                value = "是" if value else "否"
            cell = ws.cell(row=r, column=c, value=value)
            cell.border = BORDER
            if key == "probability":
                cell.number_format = "0.0%"
            if key == "risk_level":
                cell.fill = LEVEL_FILLS[value]
                cell.alignment = Alignment(horizontal="center")
    for c, (_, _, width) in enumerate(cols, start=1):
        ws.column_dimensions[get_column_letter(c)].width = width
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def _coverage_sheet(wb: Workbook, summary: dict) -> None:
    ws = wb.create_sheet("缺陷覆盖分析")
    has_label = summary["has_label"]
    titles = ["测试模块比例(%)", "测试模块数", "预计覆盖缺陷(%)", "占代码量(%)", "随机抽测(%)"]
    if has_label:
        titles.insert(2, "实际覆盖缺陷(%)")
    _header(ws, 1, titles)
    for r, p in enumerate(summary["curve"], start=2):
        values = [p["module_pct"], p["n_modules"], p["estimated"], p["loc_pct"], p["module_pct"]]
        if has_label:
            values.insert(2, p["actual"])
        for c, v in enumerate(values, start=1):
            ws.cell(row=r, column=c, value=v).border = BORDER
    for c in range(1, len(titles) + 1):
        ws.column_dimensions[get_column_letter(c)].width = 16

    chart = LineChart()
    chart.title = "按优先级测试的缺陷覆盖曲线"
    chart.x_axis.title = "已测试模块比例(%)"
    chart.y_axis.title = "覆盖缺陷比例(%)"
    chart.height, chart.width = 9, 16
    last = len(summary["curve"]) + 1
    series_cols = [3, 4, 6] if has_label else [3, 5]
    for col in series_cols:
        chart.add_data(Reference(ws, min_col=col, min_row=1, max_row=last), titles_from_data=True)
    chart.set_categories(Reference(ws, min_col=1, min_row=2, max_row=last))
    ws.add_chart(chart, f"{get_column_letter(len(titles) + 2)}2")


def _metrics_sheet(wb: Workbook, metrics: pd.DataFrame, best_model: str) -> None:
    ws = wb.create_sheet("模型评估指标")
    _header(ws, 1, [c[1] for c in METRIC_COLUMNS])
    for r, row in enumerate(metrics.to_dict(orient="records"), start=2):
        for c, (key, _) in enumerate(METRIC_COLUMNS, start=1):
            cell = ws.cell(row=r, column=c, value=row[key])
            cell.border = BORDER
            if key != "model":
                cell.number_format = "0.0000"
            if row["model"] == best_model:
                cell.font = Font(bold=True)
    for c in range(1, len(METRIC_COLUMNS) + 1):
        ws.column_dimensions[get_column_letter(c)].width = 16
    ws.cell(row=len(metrics) + 3, column=1, value=f"加粗行为当前部署的最优模型：{best_model}")


def _overview_sheet(ws, summary: dict, lines: list, info: dict) -> None:
    ws.title = "报告概览"
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 90
    ws.merge_cells("A1:B1")
    ws["A1"] = "软件测试质量分析报告"
    ws["A1"].font = Font(bold=True, size=16, color="1E3A5F")
    ws["A1"].alignment = Alignment(horizontal="center")

    c = summary["counts"]
    t = summary["top20"]
    rows = [
        ("生成时间", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        ("数据来源", info["source"]),
        ("预测模型", f"{info['model_name']}（测试集 AUC {info['test_auc']:.3f}）"),
        ("分析模块数", summary["n_modules"]),
        ("高 / 中 / 低风险", f"{c['高风险']} / {c['中风险']} / {c['低风险']}"),
        ("平均缺陷概率", f"{summary['avg_probability']:.1%}"),
        ("前 20% 模块覆盖缺陷", f"{t['defect_pct']}%（随机抽测约 20%，提升 {t['lift']} 倍）"),
        ("覆盖率计算依据", "真实缺陷标签" if summary["has_label"] else "模型预测概率估计（数据无缺陷标签）"),
    ]
    r = 3
    for key, value in rows:
        ws.cell(row=r, column=1, value=key).font = Font(bold=True)
        ws.cell(row=r, column=2, value=value)
        r += 1

    r += 1
    ws.cell(row=r, column=1, value="分析结论").font = Font(bold=True, size=12, color="1E3A5F")
    for i, line in enumerate(lines, start=1):
        r += 1
        ws.cell(row=r, column=1, value=f"结论 {i}")
        cell = ws.cell(row=r, column=2, value=line)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[r].height = 36

    r += 2
    ws.cell(row=r, column=1, value="分级测试建议").font = Font(bold=True, size=12, color="1E3A5F")
    for level, text in SUGGESTIONS.items():
        r += 1
        ws.cell(row=r, column=1, value=level).fill = LEVEL_FILLS[level]
        ws.cell(row=r, column=2, value=text)


def _to_bytes(wb: Workbook) -> io.BytesIO:
    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf


def priority_excel(ranked: pd.DataFrame) -> io.BytesIO:
    wb = Workbook()
    wb.remove(wb.active)
    _priority_sheet(wb, ranked)
    return _to_bytes(wb)


def report_excel(ranked: pd.DataFrame, summary: dict, lines: list,
                 metrics: pd.DataFrame, info: dict) -> io.BytesIO:
    wb = Workbook()
    _overview_sheet(wb.active, summary, lines, info)
    _priority_sheet(wb, ranked)
    _coverage_sheet(wb, summary)
    _metrics_sheet(wb, metrics, info["model_name"])
    return _to_bytes(wb)
