# Defect Insight —— 基于机器学习的软件缺陷预测与测试质量分析系统

本科毕业设计项目。基于 NASA MDP **JM1** 数据集（10885 条软件模块静态度量），完成
「数据上传 → 清洗 → 可视化分析 → 模型训练对比 → 单条/批量预测 → 测试优先级 → 质量分析报告」完整闭环。

- 技术栈：pandas / scikit-learn / imbalanced-learn / XGBoost / Flask / SQLite / Bootstrap 5 + Bootstrap Icons + ECharts（全部本地化，离线可演示）
- 三个模型对比：LogisticRegression、RandomForest、XGBoost；5 折分层交叉验证，SMOTE 仅在训练折内
- 当前最优模型：**RandomForest**（CV AUC 0.710，测试 AUC 0.705）

## 系统功能（左侧菜单管理后台，7 个页面）

| 页面 | 功能 |
|------|------|
| 系统首页 | 数据/模型/预测关键指标卡、风险分布、最近预测记录 |
| 数据管理 | 上传 CSV（拖拽）→ 自动清洗切分 → 一键重训；数据统计卡、处理流程、特征统计表、数据预览 |
| 可视化分析 | 类别分布、缺陷/无缺陷中位数对比、代码规模十分位缺陷率、各风险等级实际缺陷率、相关性热力图 |
| 模型对比 | 指标表（最优高亮）、交互式 ROC、雷达图、混淆矩阵、特征重要性 Top10 |
| 单模块预测 | 21 项指标输入（可一键填充高/低风险样例）→ 缺陷概率 + 风险等级 + **风险原因解释** + 测试建议 |
| 批量预测 | 上传模块清单 CSV → 按缺陷概率排出**测试优先级清单**，缺陷覆盖曲线，导出 Excel |
| 质量报告 | 自动生成**测试质量分析报告**：风险分级统计、覆盖分析、分析结论、分级测试建议，导出 4 个工作表的 Excel |

- **风险分级**：缺陷概率 ≥0.5 高风险、0.3–0.5 中风险、<0.3 低风险。测试集上三档实际缺陷率依次为 44.4% / 23.6% / 13.6%。
- **风险原因解释**：把模块各项指标与训练集比较，取超过 75% 模块水平的指标，按模型特征重要性排序列出（如「圈复杂度偏高」）。
- **测试优先级效果**（测试集 1759 个模块）：按优先级测试前 20% 模块即可覆盖 40.5% 的缺陷，是随机抽测的 2.02 倍。
- 批量数据没有缺陷标签时，用预测概率估算覆盖率，并在报告中注明。

## 环境安装

要求 Python 3.11+（开发验证于 3.11.9；pandas 3.x 不支持 3.10 及以下）。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 数据准备

原始 JM1 来自 NASA PROMISE 仓库的公开镜像（ARFF，10885 行 × 22 列）：

```bash
mkdir -p data/raw
curl -L -o data/raw/jm1.arff https://raw.githubusercontent.com/ApoorvaKrisna/NASA-promise-dataset-repository/main/jm1.arff
```

仓库已包含原始数据与最优模型，克隆后无需下载和训练即可直接启动演示；如需从零复现，执行上面下载命令与下面的训练命令。

## 启动（三条命令）

```bash
python -m src.preprocess          # 清洗 + 分层切分 → data/processed/clean.csv
python -m src.train               # 三模型训练对比 → models/best_model.joblib + results/
flask --app app.app run --port 5000
```

浏览器打开 http://127.0.0.1:5000 。其他入口：

```bash
python -m src.check_data          # 数据完整性统计
python -m src.eda                 # 重新生成 5 张探索分析图
python -m src.diagrams            # 重新生成论文流程图与系统架构图
python -m src.predict --json "{\"loc\": 31, ...}"   # 离线单条预测
pytest -q                         # 43 个测试用例
```

## 页面截图

| 系统首页 | 数据管理 |
|---|---|
| ![首页](docs/screenshots/01_home.png) | ![数据](docs/screenshots/02_data.png) |

| 可视化分析 | 模型对比 |
|---|---|
| ![分析](docs/screenshots/03_analysis.png) | ![模型](docs/screenshots/04_models.png) |

| 单模块预测 | 批量预测 |
|---|---|
| ![预测](docs/screenshots/05_predict.png) | ![批量](docs/screenshots/06_batch.png) |

| 质量报告 |
|---|
| ![报告](docs/screenshots/07_report.png) |

## 目录结构

```
defect-insight/
  data/raw/            # 原始 JM1（已进 git）
  data/processed/      # clean.csv + split_index.csv
  src/                 # config / data_io / check_data / preprocess / eda / train / evaluate / predict
                       # + features（特征中文名）/ quality（风险分级/解释/优先级/覆盖）/ report（Excel 报告）
  app/                 # Flask 入口 + 7 页面模板 + 本地化静态资源（css/app.css、js/app.js）
  models/              # joblib 最优模型（已进 git，python -m src.train 可重新复现）
  results/             # metrics.csv + roc_data.json + figures/（10 张 300dpi 图，含论文流程图/架构图）
  tests/               # pytest（43 用例，核心模块覆盖率 92%）
  docs/                # 测试用例表 / 演示脚本 / 截图
```

## 关键设计（防数据泄漏与可复现）

- 随机种子统一 42；切分与交叉验证一律分层（StratifiedKFold / stratify）。
- StandardScaler 与 SMOTE 封装在 imblearn Pipeline 中，**只在 fit（训练折）生效**，测试集保持原始分布。
- 清洗顺序：中位数填充 → 矛盾样本多数投票（平局剔除）→ 去重 → 标签 0/1。
  JM1 含 1973+ 重复行与特征相同但标签相反的矛盾样本，先投票后去重才能保留多数标签信息。
- 主指标 AUC 与 Recall（漏判缺陷代价高），F1/Accuracy 为辅；最优模型按 CV AUC 选择。
- 依赖版本在 requirements.txt 中锁定（==），两次训练 metrics.csv 逐字节一致。

## 模型指标（results/metrics.csv）

| 模型 | CV AUC | 测试 AUC | 测试 Recall | 测试 F1 | 测试 Acc |
|------|--------|----------|-------------|---------|----------|
| LogisticRegression | 0.7002 | 0.6960 | 0.5558 | 0.4529 | 0.7061 |
| **RandomForest** | **0.7100** | **0.7048** | 0.3870 | 0.4133 | 0.7595 |
| XGBoost | 0.6860 | 0.6820 | 0.3117 | 0.3762 | 0.7737 |

JM1 为噪声较大的公开数据集，文献普遍报告 AUC 0.65–0.75，本结果处于正常区间。

## 测试与文档

- `pytest -q`：43 用例全绿；`--cov=src.preprocess --cov=src.predict --cov=src.quality --cov=src.report --cov=app.app` 覆盖率 92%（quality / report 100%）。
- [docs/test_cases.md](docs/test_cases.md)：32 条用例（功能/边界/异常）。
- [docs/demo_script.md](docs/demo_script.md)：3 分钟答辩演示脚本。

## 已知限制

- 上传极端不平衡数据（如某类仅 1 条）会被分层切分拒绝并返回 400，属预期保护行为。
- 在线训练为同步接口，重训练约 1 分钟，期间页面等待属正常。
- 缺陷密度图以 LOC 十分位区间近似模块规模档（JM1 无模块分组字段）。
- 批量预测结果保存在服务进程内存中，重启后恢复为内置 JM1 测试集演示数据。
- 非调试模式下 Flask 会缓存模板，修改模板后需重启服务。