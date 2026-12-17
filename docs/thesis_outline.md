# 毕业论文提纲

题目：基于机器学习的软件缺陷预测与测试质量分析系统的设计与实现
专业方向：数据科学与大数据技术（本科）
结构：通用计算机类本科毕设七章结构；预计正文 1.2–1.5 万字。
图表原则：实验与系统章节全部复用仓库现成产物（results/figures/、results/metrics.csv、docs/screenshots/、docs/test_cases.md），不新造数据。

## 字数预算（正文合计约 14000 字）

| 章 | 内容 | 预算字数 |
|----|------|---------|
| 1 | 绪论 | 1800 |
| 2 | 相关技术与理论基础 | 2200 |
| 3 | 数据分析与预处理 | 2600 |
| 4 | 模型构建与实验分析 | 3400 |
| 5 | 系统设计与实现 | 2600 |
| 6 | 系统测试 | 1200 |
| 7 | 总结与展望 | 700 |

## 摘要 / Abstract
- 中文摘要 300–500 字：问题（测试资源有限、缺陷模块优先排序）→ 方法（JM1 + 三模型对比 + SMOTE 防泄漏 + Flask 系统）→ 结果（RandomForest CV AUC 0.710；系统闭环可用，前 20% 优先测试模块覆盖 40.5% 缺陷）→ 意义（辅助测试资源分配）。
- 关键词：软件缺陷预测；机器学习；类别不平衡；JM1；测试质量分析
- Abstract 与关键词英文对照。

## 第 1 章 绪论
### 1.1 研究背景与意义
- 软件测试成本占软件开发比重高；缺陷分布不均匀（约二成模块含多数缺陷）→ 预测缺陷概率可指导测试优先级。
- 结合本人测试实习背景一句：手工测试资源分配依赖经验，数据驱动排序是可行补充（呼应求职方向，不展开）。
### 1.2 国内外研究现状
#### 1.2.1 基于静态度量的缺陷预测（Menzies 2007；Lessmann 2008 基准）
#### 1.2.2 NASA MDP 数据质量问题（Shepperd 2013：重复/矛盾样本；本文清洗设计的依据）
#### 1.2.3 类别不平衡学习（SMOTE、class_weight；Wang & Yao 2013）
#### 1.2.4 现状小结与本文切入点（公开数据 + 可复现 + 可演示系统，而非刷指标）
### 1.3 本文主要工作
- 三点：清洗流水线（含矛盾样本多数投票）；防泄漏三模型对比实验；完整 Web 系统与测试文档。
### 1.4 论文组织结构（逐章一句话）

## 第 2 章 相关技术与理论基础
### 2.1 软件静态度量（Halstead 运算符/操作数度量、McCabe 圈复杂度；对应 JM1 的 21 个特征分组说明）
### 2.2 缺陷预测建模流程（数据→清洗→训练→评估→部署闭环图，**图 2-1 = results/figures/09_modeling_pipeline.png**）
### 2.3 三种分类模型原理（LR 线性+sigmoid；RF Bagging+特征随机；XGBoost  boosting+正则；各 150–250 字，不推公式）
### 2.4 类别不平衡与 SMOTE（插值合成少数类；为何不能对测试集做）
### 2.5 数据泄漏与防范（Scaler/SMOTE 封装进 imblearn Pipeline、分层切分、固定种子）
### 2.6 系统技术栈（Flask/Jinja2/SQLite/openpyxl/Bootstrap5/ECharts；选型理由：轻量、离线可演示）

## 第 3 章 数据分析与预处理
### 3.1 JM1 数据集介绍（NASA MDP / PROMISE 来源；10885 行 × 21 特征 + defects；C 语言项目模块）
### 3.2 数据质量分析
- 缺失：5 列各 0.05%（`?` 表示）→ **图 3-1 = results/figures/02_missing_rate.png**
- 重复行 1973+、矛盾样本（特征同标签反）→ 引用 Shepperd 2013 说明是数据集公认问题
### 3.3 清洗流水线设计
- 顺序：中位数填充 → 矛盾样本多数投票（平局剔除）→ 去重 → 标签 0/1。
- **重点论证顺序**：先去重会使冲突组必为平局、多数投票失效（本文实现踩过的坑，写成设计论证）。
- 结果：10885 → 8792 行（投票剔除 74、去重 2019）；**表 3-1 清洗各步行数变化（自制小表）**
### 3.4 分层切分与可复现性（8:2、stratify、seed=42、保存切分索引；训练/测试缺陷比例均 21.9%）
### 3.5 探索性分析
- 类别分布 21.9% → **图 3-2 = 01_class_distribution.png**
- 相关性：loc/branchCount/v(g) 与缺陷最相关 → **图 3-3 = 03_correlation_heatmap.png**
- Top10 特征箱线图（缺陷组普遍右移、长尾）→ **图 3-4 = 04_top10_boxplots.png**
- LOC 十分位缺陷密度递增（规模越大风险越高）→ **图 3-5 = 05_defect_density.png**

## 第 4 章 缺陷预测模型构建与实验分析（核心章，全部用现成图表）
### 4.1 实验设置
- 环境表（Python 3.11.9、sklearn 1.9.1、xgboost 3.2.0、imbalanced-learn 0.14.2，**表 4-1 环境版本表**，取自 requirements.txt）
- 三模型配置：LR(class_weight=balanced, max_iter=2000)、RF(默认+seed)、XGB(默认+seed)；均套 SMOTE Pipeline。
- 5 折 StratifiedKFold；SMOTE/Scaler 仅训练折内 fit；测试集 1759 行保持原始分布。
### 4.2 评价指标体系（AUC、Recall、F1、Accuracy 定义式；**主看 AUC/Recall 的理由：漏判代价不对称**）
### 4.3 三模型对比结果
- **表 4-2 = results/metrics.csv 转三线表**（CV 均值±std + 测试集四指标）
- **图 4-1 = 06_roc_comparison.png**（ROC 对比）
- 结论：RF 以 CV AUC 0.710 胜出；LR Recall 最高(0.556) 的取舍讨论。
### 4.4 最优模型分析
- **图 4-2 = 07_confusion_matrix.png**（误判结构：漏判 vs 误报数量）
- **图 4-3 = 08_feature_importance.png**（loc/branchCount 等主导，与 3.5 相关性互证）
- 阈值讨论：0.5 默认下 RF Recall 0.387；若业务更怕漏判可下调阈值或选 LR（写成分折讨论，不改实验）。
### 4.5 结果讨论与有效性威胁
- JM1 噪声大：文献 AUC 普遍 0.65–0.75（Lessmann 2008 / Hall 2012），本文 0.705 处正常区间，不夸大数据。
- 复现性：固定种子两次训练 metrics 逐字节一致（写验证方法）。
- 威胁：单数据集、默认参数未调优、矛盾样本处理策略影响标签分布（清洗后 21.9% vs 原始 19.35%）。

## 第 5 章 系统设计与实现
### 5.1 需求分析（功能：上传→清洗→分析→训练对比→单条/批量预测→测试优先级→报告导出闭环；非功能：离线演示、可复现、10 分钟部署）
### 5.2 总体架构（B/S 三层：模板层/Flask 路由层/src 算法层 + SQLite；**图 5-0 = results/figures/10_system_architecture.png**）
### 5.3 数据库设计（predictions 单表七字段含 risk_level，**表 5-1 字段表**；选型理由：单机演示零运维；批量结果进程内存暂存）
### 5.4 功能模块实现（每模块：职责 + 关键接口 + 截图）
#### 5.4.1 系统首页（统计卡片/风险分布/优先测试 Top8/最近记录；**图 5-1 = docs/screenshots/01_home.png**）
#### 5.4.2 数据管理（上传校验/清洗反馈/重训练/六步流程卡；**图 5-2 = 02_data.png**；异常输入 400 保护）
#### 5.4.3 可视化分析（ECharts 五图含各风险等级实际缺陷率 + 离线图集；**图 5-3 = 03_analysis.png**）
#### 5.4.4 模型评估（指标表高亮 + 交互 ROC/雷达图/混淆矩阵/重要性；**图 5-4 = 04_models.png**）
#### 5.4.5 单模块预测与风险原因解释（21 特征分组表单/示例填充/概率条/风险因素与建议/SQLite 落库/Excel 导出；**图 5-5 = 05_predict.png**）
#### 5.4.6 批量预测与测试优先级（模板下载/批量上传/优先级清单/覆盖曲线/清单导出；**图 5-6 = 06_batch.png**）
#### 5.4.7 测试质量分析报告（分级统计/自动结论/分级建议/四工作表 Excel；**图 5-7 = 07_report.png**）
### 5.5 关键实现细节（线上/离线同函数同结果；百分位解释：并列取中间排名+风险方向翻转；覆盖率实测/估算口径区分；前端资源本地化与后台布局）

## 第 6 章 系统测试
### 6.1 测试环境与方法（pytest 9.2.0 + pytest-cov；单元/接口/浏览器手工三层）
### 6.2 测试用例设计（32 条：功能 22/边界 6/异常 4；**表 6-1 摘录 docs/test_cases.md 12 条**：含分级边界、并列百分位、无标签覆盖估算、批量非法行跳过）
### 6.3 测试结果与分析（43 用例全绿；核心模块覆盖率 92%（quality/report 100%）≥ 60% 目标；七页面浏览器闭环验收零报错；线上/离线一致性 0.26=0.26）

## 第 7 章 总结与展望
### 7.1 工作总结（对照 1.3 三点逐条收）
### 7.2 不足与展望（KC1/PC1 跨数据集泛化验证；阈值/超参调优；更多清洗策略对比；不做深度学习的原因与边界）

## 参考文献（起步清单，按 GB/T 7714 排版，正文引用处标注）
1. Menzies T, Greenwald J, Frank A. Data mining static code attributes to learn defect predictors. IEEE TSE, 2007.
2. Shepperd M, Song Q, Sun Z, et al. Data quality: some comments on the NASA software defect datasets. IEEE TSE, 2013.
3. Lessmann S, Baesens B, Mues C, et al. Benchmarking classification models for software defect prediction. IEEE TSE, 2008.
4. Hall T, Beecham S, Bowes D, et al. A systematic literature review on fault prediction performance in software engineering. IEEE TSE, 2012.
5. Chawla N V, Bowyer K W, Hall L O, et al. SMOTE: synthetic minority over-sampling technique. JAIR, 2002.
6. Breiman L. Random forests. Machine Learning, 2001.
7. Chen T, Guestrin C. XGBoost: a scalable tree boosting system. KDD, 2016.
8. Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: machine learning in Python. JMLR, 2011.
9. He H, Garcia E A. Learning from imbalanced data. IEEE TKDE, 2009.
10. Wang S, Yao X. Using class imbalance learning for software defect prediction. IEEE Transactions on Reliability, 2013.
11. Jiang Y, Cukic B, Ma Y. Techniques for evaluating fault prediction models. Empirical Software Engineering, 2008.
12. Menzies T, et al. The PROMISE repository of software engineering databases. University of Ottawa, 2005.
13. Pallets. Flask Documentation (3.1.x).
14. Apache Software Foundation. ECharts Documentation (5.5.x).

## 致谢 / 附录（按学校习惯可选）
- 附录 A：3 分钟演示脚本（docs/demo_script.md）
- 附录 B：核心代码清单（preprocess.clean / train.build_pipelines，可选）

## 写作顺序与时间估计（材料现成度排序）
1. 第 3、4 章（2–3 天）：图表指标全现成，边贴图边写分析，最快出字数。（初稿已完成）
2. 第 5、6 章（2 天）：截图与测试表现成。（初稿已完成，2026-12-17 已按 7 页面新版系统修订）
3. 第 2 章（1–2 天）：原理综述，参考文献已列。（初稿已完成）
4. 第 1、7 章 + 摘要（1–2 天）：最后写，呼应全文。（初稿已完成，参考文献 08-参考文献.md）
5. 补两张图（预处理流程图、系统架构图）+ 格式排版（0.5–1 天，可由 AI 代画）。（两张图已于 2026-12-17 完成，剩格式排版）
合计约 7–10 天初稿；之后留导师修改轮次。

## 待补图清单
- ~~图 2-1 缺陷预测建模闭环流程图~~ 已画：09_modeling_pipeline.png（python -m src.diagrams 可重生成）
- ~~图 5-0 系统总体架构图~~ 已画：10_system_architecture.png
- 表 3-1 清洗各步行数变化（数字已有：10885→8817→8792，投票/去重口径见第 3 章）