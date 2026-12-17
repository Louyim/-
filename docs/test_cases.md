# 测试用例表

自动化用例由 `pytest -q` 执行（tests/ 目录）；浏览器用例手工执行。
共 43 个自动化用例全部通过。覆盖率：`pytest --cov=src.preprocess --cov=src.predict --cov=src.quality --cov=src.report --cov=app.app`，实测 92%（目标 ≥60%），其中 quality / report 模块 100%。

| 编号 | 类型 | 模块 | 输入 / 前置条件 | 步骤 | 预期结果 | 结果 |
|------|------|------|----------------|------|----------|------|
| TC01 | 功能 | preprocess.clean | 含缺失值的 40 行数据 | 调用 clean | 无缺失值，标签仅 0/1 | 通过（test_clean_no_missing_and_binary_label） |
| TC02 | 功能 | preprocess.clean | 含 1 行完全重复的数据 | 调用 clean | 重复行被删除 | 通过（test_clean_dedup） |
| TC03 | 功能 | preprocess.clean | 3 行同特征（2 true 1 false）+ 2 行同特征（1 true 1 false） | 调用 clean | 多数组保留 1 行标签 1；平局组全部剔除 | 通过（test_clean_conflict_majority_and_tie） |
| TC04 | 异常 | preprocess.clean | 标签列含非法值 "maybe" | 调用 clean | 抛 ValueError | 通过（test_clean_invalid_label_raises） |
| TC05 | 功能 | preprocess.make_split | 200 行清洗后数据 | 两次切分 | 8:2 分层、缺陷比例一致、两次结果完全相同 | 通过（test_split_stratified_and_deterministic） |
| TC06 | 功能 | predict.predict_one | 合法 21 特征 JSON | 调用 | 概率 ∈ [0,1]，含模型名/结论 | 通过（test_predict_one_valid） |
| TC07 | 边界 | predict.predict_one | 缺少 loc 特征 | 调用 | 抛 ValueError「缺少特征」 | 通过（test_predict_one_missing_feature） |
| TC08 | 异常 | predict.predict_one | loc="abc" 非法数值 | 调用 | 抛 ValueError「非法」 | 通过（test_predict_one_invalid_value） |
| TC09 | 功能 | predict 一致性 | 同一条样本 | 单条 vs 批量预测 | 概率差 < 1e-6 | 通过（test_predict_one_matches_batch） |
| TC10 | 功能 | API 首页/页面 | 服务已启动 | GET / /data /analysis /models /predict /batch /report | 全部 200，首页含「系统首页」 | 通过（test_index_ok、test_pages_ok） |
| TC11 | 功能 | API /api/overview | 已有清洗数据 | GET | 含 class_dist/corr/level_stats/compare/density；高风险档实际缺陷率 > 低风险档；十分位样本数之和 = 总行数 | 通过（test_overview_fields） |
| TC12 | 功能 | API /api/predict | 合法特征 JSON | POST | 200，概率入库，历史可查 | 通过（test_predict_valid_and_history） |
| TC13 | 异常 | API /api/predict | 数组 body / 缺特征 body | POST | 400 | 通过（test_predict_bad_body） |
| TC14 | 边界 | API /api/upload | 空 CSV 文件 | POST | 400「空文件」 | 通过（test_upload_empty_file） |
| TC15 | 边界 | API /api/upload | 只有 2 列的 CSV | POST | 400「缺少列」 | 通过（test_upload_missing_columns） |
| TC16 | 功能 | API /api/upload | 分层抽样 200 行合法 CSV | POST | 200，清洗后 200 行并落盘 | 通过（test_upload_valid） |
| TC17 | 边界 | API /api/upload | 极端不平衡 CSV（499:1） | POST | 400，分层切分拒绝 | 通过（curl 手工验证） |
| TC18 | 功能 | API /api/retrain | 已上传数据 | POST | 200，返回三模型指标与最优模型 | 通过（test_retrain） |
| TC19 | 功能 | API /api/export | 已有 1 条预测记录 | GET | 200，xlsx 可被 pandas 读回 | 通过（test_export_excel） |
| TC20 | 功能 | 前端闭环 | 浏览器打开首页 | 上传→分析→预测→批量优先级→质量报告→导出 全流程 | 控制台 0 报错，结果与离线一致 | 见 README 截图（docs/screenshots/01–07） |
| TC21 | 功能 | 复现性 | 固定 seed=42 | 连续两次 python -m src.train | metrics.csv 完全一致 | 通过（diff 验证） |
| TC22 | 功能 | quality.risk_level | 概率 0.5 / 0.4999 / 0.3 / 0.2999 | 调用 | 依次为高/中/中/低风险（边界值归高一档） | 通过（test_risk_level_boundaries） |
| TC23 | 边界 | quality.percentiles | 某指标取值 0（训练集中大量并列 0） | 计算百分位 | 取并列中间排名，不会被误判为高百分位 | 通过（test_percentile_ties_use_middle_rank） |
| TC24 | 功能 | quality.explain | 各项指标取训练集最小值 / 最大值 | 调用 | 小模块无风险因素；大模块列出 5 个因素且字段完整；「l」按越低越危险处理 | 通过（test_explain_*、test_lower_is_riskier_direction） |
| TC25 | 功能 | API /api/predict 风险解释 | 高风险样例（/api/sample?kind=high） | POST | 风险等级为高风险，返回风险因素（百分位均 ≥75）与测试建议 | 通过（test_predict_returns_explanation、test_sample_kinds） |
| TC26 | 功能 | quality.prioritize / coverage | 200 个带标签模块 | 排序并计算覆盖曲线 | 排名连续、概率递减；覆盖曲线单调，终点 100% | 通过（test_prioritize_*、test_coverage_curve_monotonic） |
| TC27 | 功能 | API /api/batch | 30 个带 module 列与标签的合法模块 | POST 上传 | 200，按概率降序；记为最近一次批量结果 | 通过（test_batch_upload_valid） |
| TC28 | 功能 | API /api/batch | 不含 defects 标签列的模块清单 | POST 上传 | 200，覆盖率改用预测概率估算，结果不含实际标签 | 通过（test_batch_upload_without_label、test_summarize_without_label） |
| TC29 | 异常 | API /api/batch | 缺少 loc 特征列 | POST 上传 | 400「缺少特征列：loc」 | 通过（test_batch_missing_feature） |
| TC30 | 边界 | API /api/batch | 30 行中 1 行 loc="abc" | POST 上传 | 跳过非法行，skipped=1，分析 29 个模块 | 通过（test_batch_non_numeric_rows_skipped） |
| TC31 | 功能 | API /api/batch/demo、template | 服务刚启动 | 获取最近结果 / 加载演示 / 下载模板 | 默认为内置 JM1 测试集；模板首列 module 共 22 列 | 通过（test_batch_demo_and_latest_default、test_batch_template） |
| TC32 | 功能 | 质量报告与导出 | 已有批量结果 | 打开 /report，导出优先级清单与报告 | 页面含分析结论；报告 Excel 含 4 个工作表及覆盖曲线图 | 通过（test_report_page_has_conclusions、test_batch_and_report_export、test_excel_reports） |
