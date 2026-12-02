# Defect Insight —— 基于机器学习的软件缺陷预测与测试质量分析系统

本科毕业设计项目。基于 NASA MDP **JM1** 数据集（10885 条软件模块静态度量），完成
「数据上传 → 清洗 → 可视化分析 → 模型训练对比 → 在线预测 → 报告导出」完整闭环。

- 技术栈：pandas / scikit-learn / imbalanced-learn / XGBoost / Flask / SQLite / Bootstrap 5 + ECharts（全部本地化，离线可演示）
- 三个模型对比：LogisticRegression、RandomForest、XGBoost；5 折分层交叉验证，SMOTE 仅在训练折内
- 当前最优模型：**RandomForest**（CV AUC 0.710，测试 AUC 0.705）

## 环境安装

要求 Python 3.10+（开发验证于 3.11.9）。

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

`data/raw/` 与 `models/` 按任务书要求不进 git；克隆仓库后执行上面命令 + 下面的训练命令即可完整复现。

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
python -m src.predict --json "{\"loc\": 31, ...}"   # 离线单条预测
pytest -q                         # 19 个测试用例
```

## 页面截图

| 首页概览 | 数据管理 |
|---|---|
| ![首页](docs/screenshots/01_home.png) | ![数据](docs/screenshots/02_data.png) |

| 可视化分析 | 模型对比 |
|---|---|
| ![分析](docs/screenshots/03_analysis.png) | ![模型](docs/screenshots/04_models.png) |

| 在线预测 |
|---|
| ![预测](docs/screenshots/05_predict.png) |

## 目录结构

```
defect-insight/
  data/raw/            # 原始 JM1（不进 git）
  data/processed/      # clean.csv + split_index.csv
  src/                 # config / data_io / check_data / preprocess / eda / train / evaluate / predict
  app/                 # Flask 入口 + 5 页面模板 + 本地化静态资源
  models/              # joblib 最优模型（不进 git，python -m src.train 复现）
  results/             # metrics.csv + figures/（8 张 300dpi 图）
  tests/               # pytest（19 用例，核心模块覆盖率 83%）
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

- `pytest -q`：19 用例全绿；`--cov=src.preprocess --cov=src.predict --cov=app.app` 覆盖率 83%。
- [docs/test_cases.md](docs/test_cases.md)：21 条用例（功能/边界/异常）。
- [docs/demo_script.md](docs/demo_script.md)：3 分钟答辩演示脚本。

## 已知限制

- 上传极端不平衡数据（如某类仅 1 条）会被分层切分拒绝并返回 400，属预期保护行为。
- 在线训练为同步接口，重训练约 1 分钟，期间页面等待属正常。
- 缺陷密度图以 LOC 十分位区间近似模块规模档（JM1 无模块分组字段）。