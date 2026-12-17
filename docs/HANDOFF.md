# AI 交接文档（Handoff）

> 本文档写给**接手本项目的 AI 助手**：读完这一份 + 仓库内文件，即可在任意新电脑上完整复现系统并继续完成毕业论文的全部剩余工作，无需任何历史对话。
> 最后更新：2026-12-17（系统大改版：左侧菜单后台 + 批量优先级 + 风险解释 + 质量报告，7 页面 / 43 用例）。

---

## 1. 项目背景与最终目标

- **用户**：数据科学与大数据技术专业本科生（2027 届），求职方向为软件测试。
- **任务**：毕业设计《基于机器学习的软件缺陷预测与测试质量分析系统的设计与实现》。
- **依据**：任务书 `docs/毕业设计任务书-软件缺陷预测与测试质量分析系统.docx`（已按用户确认修订过 6 处不合理项 + 清洗顺序表述 + git 收录策略，**以仓库内这份为准**）。
- **最终交付**：① 可运行的代码系统（已完成，2026-12-17 大改版）；② 一篇约 1.4 万字的毕业论文（**七章 + 摘要 + 参考文献初稿已全部完成，剩排版与两张待补图**）；③ 答辩演示材料（已完成）。
- **仓库**：https://github.com/Louyim/-.git （公开，默认分支 `main`，用户 GitHub 账号 `Louyim`）。仓库自包含：原始数据、训练好的模型、全部图表文档都在 git 里。

## 2. 新电脑环境搭建（从零到可运行）

前提：Python **3.11+**（本项目在 3.11.9 验证；pandas 3.x / numpy 2.4 不支持 3.10 及以下）、git、可联网（仅装依赖时需要）。

```bash
# 仓库名是 "-"，务必指定克隆目录名，避免后续 cd 麻烦
git clone https://github.com/Louyim/-.git defect-insight
cd defect-insight

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate

pip install -r requirements.txt        # 版本已锁定，约 1–2 分钟
flask --app app.app run --port 5000    # 打开 http://127.0.0.1:5000
```

- **不需要**下载数据、不需要重新训练：`data/raw/jm1.arff`（856KB）与 `models/best_model.joblib`（24MB）已在仓库中。
- 不进 git 的只有：`.venv/`（平台绑定，重建即可）和 `instance/`（运行时 SQLite，启动自动创建）。
- 向 GitHub 推送需要认证：新机器上自行 `gh auth login`（设备码浏览器授权）或配置 PAT；提交身份用用户自己的 `git config user.name / user.email`（**不要**把用户邮箱等个人信息写进公开仓库文件）。
- 非 Windows 机器注意：`src/eda.py` 与 `src/evaluate.py` 的中文字体设置为 `Microsoft YaHei / SimHei`，Mac/Linux 需换成系统可用中文字体（如 `PingFang SC`、`Noto Sans CJK SC`），否则图表中文变方框。

## 3. 当前完成状态（全部已验收，勿重复做）

| 事项 | 状态 |
|------|------|
| 任务书修订（用户已确认全部改动） | ✅ docs/ 内 docx |
| 数据检查 / 清洗 / 切分（seed=42 可复现） | ✅ src/check_data.py、preprocess.py |
| EDA 5 张图 + 评估 3 张图（300dpi） | ✅ results/figures/01–08.png |
| 三模型对比训练，最优 RandomForest 已保存 | ✅ src/train.py、models/ |
| Flask 系统 7 页面（左侧菜单后台）+ 上传/重训/预测/批量/报告/导出 API | ✅ app/ |
| 批量预测 + 测试优先级、风险原因解释、测试质量分析报告（Excel 4 表） | ✅ src/quality.py、report.py、features.py |
| pytest 43 用例全绿，核心模块覆盖率 92%（quality/report 100%） | ✅ tests/ |
| 浏览器全流程验收（上传→分析→预测→批量→报告→导出，0 控制台错误） | ✅ docs/screenshots/01–07.png |
| 测试用例文档 32 条 | ✅ docs/test_cases.md |
| 3 分钟答辩演示脚本 | ✅ docs/demo_script.md（已按 7 页面改版，含风险解释与优先级演示） |
| README（安装/命令/指标/设计说明） | ✅ README.md |
| **毕业论文提纲**（7 章、字数预算、图表映射、14 条参考文献） | ✅ docs/thesis_outline.md |
| 论文第 3、4 章初稿 | ✅ docs/thesis/（与新版系统无冲突） |
| 论文第 5、6 章初稿 | ✅ docs/thesis/（2026-12-17 已按新版 7 页面/43 用例修订） |
| 论文第 1、2、7 章 + 中英文摘要 + 参考文献 | ✅ docs/thesis/（2026-12-17 完成初稿，全文七章齐了） |
| 建模闭环流程图（图 2-1）、系统架构图（图 5-0） | ✅ results/figures/09、10.png（src/diagrams.py 可重生成） |
| 可选加分项：KC1/PC1 跨数据集泛化实验 | ❌ 未做（非必需） |

## 4. 目录结构与常用命令

```
defect-insight/
├── src/            算法层：config / data_io / check_data / preprocess / eda / train / evaluate / predict
│                   + features（特征中文名/风险方向）/ quality（分级/解释/优先级/覆盖）/ report（Excel 报告）
├── app/            Flask 应用工厂 + 7 个 Jinja2 模板（base 含左侧菜单）+ static/css/app.css、js/app.js
│                   + 本地化 Bootstrap 5.3.3 / Bootstrap Icons 1.11.3 / ECharts 5.5.1
├── tests/          43 个 pytest 用例（preprocess 5 / predict 4 / quality 11 / api 23）
├── data/raw/       jm1.arff（NASA MDP，PROMISE）
├── data/processed/ clean.csv + split_index.csv（清洗与切分产物）
├── models/         best_model.joblib + model_meta.json
├── results/        metrics.csv + roc_data.json（前端交互 ROC）+ figures/01–10.png
└── docs/           任务书 docx / thesis_outline.md / test_cases.md / demo_script.md / screenshots/ / 本文档
```

```bash
python -m src.check_data     # 原始数据统计
python -m src.preprocess     # 清洗 + 分层切分（覆盖 data/processed/）
python -m src.eda            # 重生成 5 张 EDA 图
python -m src.diagrams       # 重生成论文流程图/架构图（09、10）
python -m src.train          # 三模型 CV + 测试集评估，重生成 metrics.csv、图 06–08、models/
python -m src.predict --json '{"loc": 100, ...}'   # 离线单条预测（21 特征）
pytest -q                    # 43 用例
pytest --cov=src.preprocess --cov=src.predict --cov=src.quality --cov=src.report --cov=app.app -q  # 覆盖率 92%
# Git Bash 下运行 Python 前加 PYTHONIOENCODING=utf-8，否则中文输出报 GBK 错误
```

**复现验收基准**（固定 seed=42，两次运行 metrics.csv 应逐字节一致）：
- 清洗：10885 → 8792 行（矛盾投票剔除 74、去重 2019），缺陷率 21.9%；训练 7033 / 测试 1759。
- 最优模型 RandomForest：CV AUC **0.7100±0.0181**；测试集 AUC **0.7048**、Recall **0.3870**、F1 **0.4133**、Acc **0.7595**。
- LR 测试 AUC 0.6960 / Recall 0.5558；XGB 测试 AUC 0.6820。完整数字见 `results/metrics.csv`。
- 线上 `/api/predict` 与离线 `src/predict.py` 同一输入结果必须一致（验收样例概率 0.26）。

## 5. 关键设计决策与已知坑（改代码前必读）

1. **清洗顺序不可颠倒**：中位数填充 → 矛盾样本多数投票（按重复副本计票，平局剔除）→ 去重 → 标签 0/1。若先去重，冲突组必为 2 行平局，多数投票成死代码。这是本项目踩过并修复的坑，论文第 3 章要把它写成设计论证。
2. **防泄漏**：StandardScaler（仅 LR）与 SMOTE 封装在 imblearn `Pipeline` 内，只在训练折 fit；StratifiedKFold 5 折；测试集保持原始分布，绝不做重采样。
3. **pandas 3.x 兼容**：字符串列 dtype 是 `str` 不是 `object`，判断数值列用 `pd.api.types.is_numeric_dtype`；`to_numeric(errors='ignore')` 已移除，用 try/except。
4. **JM1 原始文件按标签排序**（缺陷样本在前）：`head -n` 截取做测试样本会导致分层切分失败（这是正确保护行为）；构造测试数据要分层抽样。
5. 模型配置：LR(`class_weight='balanced'`, `max_iter=2000`)、RF(默认)、XGB(默认, `eval_metric='logloss'`)，全部 seed=42；按 CV AUC 选最优。阈值 0.5，RF Recall 偏低（0.387）是已知取舍，论文 4.4 写阈值讨论即可，**不要为刷指标改实验**。
6. JM1 噪声大（重复/矛盾样本是数据集公认问题，引 Shepperd 2013），文献 AUC 普遍 0.65–0.75，本文 0.705 属正常区间，论文中不夸大。
7. 前端断点用 `sm` 不是 `md`（窄面板兼容）；Bootstrap/ECharts 已本地化到 `app/static`，离线可演示，不要改回 CDN。
8. Windows 下读 JSON 一律 `encoding='utf-8'`（默认 GBK 会炸）。
9. **风险分级**：概率 ≥0.5 高 / 0.3–0.5 中 / <0.3 低（`src/quality.py` 的 HIGH、MEDIUM）。测试集 1759 模块：336/424/999，各档实际缺陷率 44.4%/23.6%/13.6%。
10. **风险原因解释**：每项指标在训练集中的百分位（并列值取中间排名，否则大量 0 值会被误判为高）；`l`（程序级别）越低越危险，方向已翻转；取 ≥75 百分位的指标按 RF 特征重要性排序。
11. **测试优先级/覆盖**：按概率降序排名；有标签用实际缺陷算覆盖率，无标签用预测概率累计估算并在报告中注明。测试集前 20% 模块覆盖 40.5% 缺陷，提升 2.02 倍。
12. 批量结果存在进程内存 `_LAST_BATCH`，重启后回到内置 JM1 测试集；测试 fixture 每次清空它。
13. 非 debug 模式下 Flask 缓存模板，改模板后必须重启服务再验收。

## 6. 剩余工作清单（按此顺序做）

### 6.0 第 5、6 章与演示脚本已修订（2026-12-17 完成）
- 第 5 章：7 页面左侧菜单后台，含 5.4.6 批量预测与测试优先级、5.4.7 测试质量分析报告，单模块预测含风险原因解释；图 5-1…5-7 = docs/screenshots/01…07。
- 第 6 章：32 条用例、43 自动化、核心覆盖率 92%；截图 01–07。
- thesis_outline.md 与 demo_script.md 已同步。
- 可选：第 4 章新增一小节「面向测试的应用效果」：风险分级实际缺陷率 + 前 20% 覆盖 40.5%（数字见第 5 节第 9、11 条）。

### 6.1 毕业论文正文（初稿已全部完成，以下为原写作计划，供修改时参考）
- **唯一依据**：`docs/thesis_outline.md`（七章 + 摘要 + 参考文献初稿均已在 docs/thesis/） —— 7 章结构、每章字数预算（合计约 14000 字）、每一节写什么、**每张图表对应仓库哪个现成文件**都已写明。用户明确要求：实验与系统章节全部复用仓库现成图表和指标，不新造数据。
- 写作顺序（材料现成度排序）：**第 3、4 章 → 第 5、6 章 → 第 2 章 → 第 1、7 章 + 摘要**。
- 学校**没有提供模板**，用通用计算机类本科毕设结构；参考文献按 GB/T 7714，提纲已列 14 条起步清单。
- 图表映射速查：图 3-1=02_missing_rate，3-2=01_class_distribution，3-3=03_correlation_heatmap，3-4=04_top10_boxplots，3-5=05_defect_density；图 4-1=06_roc_comparison，4-2=07_confusion_matrix，4-3=08_feature_importance；表 4-2=metrics.csv 转三线表；图 5-1…5-7=docs/screenshots/01…07（06_batch 批量、07_report 报告）；表 6-1 摘录 test_cases.md。
- 产出形式建议：Markdown 初稿放 `docs/thesis/`（每章一个文件），最终排版 docx 可用 office 类工具生成；**先和用户确认产出格式与存放位置**。

### 6.2 补两张图（已完成，以下留档）
- 图 2-1 缺陷预测建模闭环流程图：数据→清洗→切分→Pipeline 训练→CV/测试评估→joblib 部署→Flask 预测→落库/导出。
- 图 5-0 系统总体架构图：B/S 三层（Jinja2 模板层 / Flask 路由层 / src 算法层）+ SQLite + 本地静态资源。
- 已用 matplotlib 画好（src/diagrams.py），300dpi、中文标注；论文与提纲中的"待补"标记已更新为文件映射。

### 6.3 可选加分项（先问用户要不要做）
- KC1/PC1 跨数据集泛化实验（PROMISE 可下载，复用现有 pipeline，工作量约半天）；做了写进 7.2 展望或第 4 章补充节。
- 阈值/超参调优对比。**默认不做**，用户偏好最低难度可交付方案。

### 6.4 收尾
- 论文定稿后更新 README 与提纲状态；所有新增文件 commit + push 到 `main`（推送前按第 7 节约定先确认）。

## 7. 与用户的协作约定（必须遵守）

1. **全程中文交流**。
2. **重要步骤先询问用户意见再动手**：推送/覆盖远端、删除文件、改变方案范围、论文产出格式等，用提问确认，不要自作主张。
3. 学业方案默认给**最低难度、可直接照做**的版本：公开数据 + sklearn 调库 + 模板化系统；不自研算法、不上深度学习、不爬虫。先满足硬性要求再谈亮点。
4. 用户是本科生而非专业开发者：解释要通俗，命令给完整可复制的，别只给思路。
5. 长时任务（训练、安装）保持输出可见，分步汇报验收结果。
6. 涉及学校/导师的具体要求（格式、字数、查重）拿不准时，给用户一句可直接转发去问导师的确认话术。

## 8. 接手自检清单

- [ ] `git clone` 成功，`pip install -r requirements.txt` 无报错
- [ ] `pytest -q` → 43 passed
- [ ] `flask --app app.app run` → 7 个页面可打开，预测一条样例、批量演示、导出报告成功
- [ ] `python -m src.train` → metrics.csv 与第 4 节基准数字一致（非 Windows 先改字体）
- [ ] 通读 `docs/thesis_outline.md` 与任务书 docx
- [ ] 向用户确认：从第 3、4 章初稿开始写？论文产出格式（Markdown/docx）？两张待补图现在画吗？