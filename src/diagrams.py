"""论文示意图：python -m src.diagrams，产出建模流程图与系统架构图（300dpi）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from .config import FIGURES_DIR

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
DPI = 300
BLUE, LIGHT, ORANGE, GREEN = "#4C72B0", "#EAF0F8", "#DD8452", "#55A868"


def box(ax, x, y, w, h, text, fc=LIGHT, ec=BLUE, fs=11, bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.4))
    lines = text.split("\n")
    if len(lines) > 1 and bold_first:
        ax.text(x + w / 2, y + h * 0.68, lines[0], ha="center", va="center",
                fontsize=fs, fontweight="bold", color="#1F3A5F")
        ax.text(x + w / 2, y + h * 0.32, "\n".join(lines[1:]), ha="center", va="center",
                fontsize=fs - 1.5, color="#444444")
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#1F3A5F")


def arrow(ax, p1, p2, dashed=False, color="#555555"):
    ax.annotate("", xy=p2, xytext=p1,
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color=color,
                                linestyle="--" if dashed else "-", shrinkA=2, shrinkB=2))


def modeling_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(12, 7.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.6, 8)
    ax.axis("off")
    w, h, xs, ys = 3.3, 1.5, [0.5, 4.35, 8.2], [5.9, 3.3, 0.7]
    steps = [
        (0, 0, "① 原始数据\nJM1：10885 行 × 21 特征 + 标签"),
        (1, 0, "② 数据清洗\n中位数填充 → 矛盾投票 → 去重"),
        (2, 0, "③ 分层切分\n训练 7033 / 测试 1759，seed=42"),
        (2, 1, "④ Pipeline 训练\nScaler / SMOTE 仅在训练折拟合"),
        (1, 1, "⑤ 交叉验证选最优\n5 折分层，按 CV AUC 比较三模型"),
        (0, 1, "⑥ 测试集评估\nAUC / Recall / F1 / Accuracy"),
        (0, 2, "⑦ 模型部署\n最优模型 joblib 持久化"),
        (1, 2, "⑧ Flask 在线预测\n单模块预测 + 批量预测"),
        (2, 2, "⑨ 质量分析与导出\n优先级清单 / 覆盖曲线 / Excel 报告"),
    ]
    for cx, ry, text in steps:
        box(ax, xs[cx], ys[ry], w, h, text)
    for a, b in [(0, 1), (1, 2)]:  # 第一行左→右
        arrow(ax, (xs[a] + w, ys[0] + h / 2), (xs[b], ys[0] + h / 2))
    arrow(ax, (xs[2] + w / 2, ys[0]), (xs[2] + w / 2, ys[1] + h))  # ③→④
    for a, b in [(2, 1), (1, 0)]:  # 第二行右→左
        arrow(ax, (xs[a], ys[1] + h / 2), (xs[b] + w, ys[1] + h / 2))
    arrow(ax, (xs[0] + w / 2, ys[1]), (xs[0] + w / 2, ys[2] + h))  # ⑥→⑦
    for a, b in [(0, 1), (1, 2)]:  # 第三行左→右
        arrow(ax, (xs[a] + w, ys[2] + h / 2), (xs[b], ys[2] + h / 2))
    # 反馈回路：新数据上传触发重训练
    x_fb = xs[2] + w + 0.35
    arrow(ax, (xs[2] + w, ys[2] + h / 2), (x_fb, ys[2] + h / 2), dashed=True, color=ORANGE)
    ax.plot([x_fb, x_fb], [ys[2] + h / 2, ys[0] + h / 2], "--", lw=1.6, color=ORANGE)
    arrow(ax, (x_fb, ys[0] + h / 2), (xs[2] + w, ys[0] + h / 2), dashed=True, color=ORANGE)
    ax.text(x_fb + 0.12, (ys[0] + ys[2] + h) / 2, "新数据上传 → 清洗 → 重训练\n（/api/upload、/api/retrain）",
            ha="left", va="center", fontsize=10, color=ORANGE, rotation=90)
    ax.text(6, 7.75, "缺陷预测建模闭环流程", ha="center", fontsize=16, fontweight="bold", color="#1F3A5F")
    ax.text(6, -0.35, "约束：先切分后拟合，预处理仅作用于训练数据；测试集保持原始分布，不做重采样",
            ha="center", fontsize=10.5, color="#666666")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "09_modeling_pipeline.png", dpi=DPI)
    plt.close(fig)


def system_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11, 8.4))
    ax.set_xlim(0, 11)
    ax.set_ylim(-0.4, 10.4)
    ax.axis("off")

    def layer(y, h, title, sub):
        ax.add_patch(FancyBboxPatch((0.3, y), 10.4, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    fc="#F7F9FC", ec="#8899AA", lw=1.2))
        ax.text(0.62, y + h - 0.32, title, fontsize=13, fontweight="bold", color="#1F3A5F")
        ax.text(10.4, y + h - 0.32, sub, fontsize=9.5, color="#777777", ha="right")

    # 表现层
    layer(7.5, 2.5, "表现层（浏览器）", "全部静态资源本地化，离线可演示")
    box(ax, 0.7, 7.85, 3.1, 1.35, "Jinja2 模板（7 页面）\n左侧菜单管理后台布局", fs=10.5)
    box(ax, 3.95, 7.85, 3.1, 1.35, "Bootstrap 5 + Icons\n样式与响应式布局", fs=10.5)
    box(ax, 7.2, 7.85, 3.1, 1.35, "ECharts 5\n交互图表与覆盖曲线", fs=10.5)
    # 应用层
    layer(4.7, 2.2, "应用层（Flask）", "应用工厂 create_app，请求校验与业务编排")
    box(ax, 0.7, 5.05, 3.1, 1.2, "页面路由 + 18 个数据接口\n上传 / 预测 / 批量 / 导出", fs=10.5)
    box(ax, 3.95, 5.05, 3.1, 1.2, "SQLite：predictions 表\n单模块预测记录落库", fs=10.5)
    box(ax, 7.2, 5.05, 3.1, 1.2, "进程内批量结果缓存\n批量页 / 报告页共享", fs=10.5)
    # 算法层
    layer(1.9, 2.2, "算法层（src 包，对 Flask 零依赖）", "线上与离线调用同一函数，结果一致")
    box(ax, 0.7, 2.25, 2.35, 1.2, "preprocess / train\n清洗与三模型训练", fs=10)
    box(ax, 3.2, 2.25, 2.35, 1.2, "predict\n单条 / 批量预测", fs=10)
    box(ax, 5.7, 2.25, 2.35, 1.2, "quality / features\n风险分级·解释·覆盖", fs=10)
    box(ax, 8.2, 2.25, 2.35, 1.2, "report\nExcel 报告生成", fs=10)
    # 数据层
    layer(0.1, 1.2, "数据层（文件存储）", "data/ 清洗数据与切分索引 · models/ 模型文件 · results/ 指标与图表")

    for y1, y2, label in [(7.5, 6.9, "HTTP 请求 / JSON 响应"), (4.7, 4.1, "模块调用（不重写算法）"), (1.9, 1.3, "读写文件 / joblib 模型")]:
        arrow(ax, (4.6, y1), (4.6, y2 + 0.02))
        arrow(ax, (6.4, y2 + 0.02), (6.4, y1))
        ax.text(5.5, (y1 + y2) / 2, label, ha="center", va="center", fontsize=10, color="#555555",
                bbox=dict(fc="white", ec="none", pad=1.5))
    ax.text(5.5, 10.15, "系统总体架构（B/S 三层）", ha="center", fontsize=16, fontweight="bold", color="#1F3A5F")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "10_system_architecture.png", dpi=DPI)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    modeling_pipeline()
    system_architecture()
    print("已生成 09_modeling_pipeline.png、10_system_architecture.png")


if __name__ == "__main__":
    main()
