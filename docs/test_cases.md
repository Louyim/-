# 测试用例表

自动化用例由 `pytest -q` 执行（tests/ 目录）；浏览器用例手工执行。
覆盖率：`pytest --cov=src.preprocess --cov=src.predict --cov=app.app`，实测 83%（目标 ≥60%）。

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
| TC10 | 功能 | API 首页/页面 | 服务已启动 | GET / /data /analysis /models /predict | 全部 200 | 通过（test_index_ok、test_pages_ok） |
| TC11 | 功能 | API /api/overview | 已有清洗数据 | GET | 含 class_dist/corr/risk_top，Top15 | 通过（test_overview_fields） |
| TC12 | 功能 | API /api/predict | 合法特征 JSON | POST | 200，概率入库，历史可查 | 通过（test_predict_valid_and_history） |
| TC13 | 异常 | API /api/predict | 数组 body / 缺特征 body | POST | 400 | 通过（test_predict_bad_body） |
| TC14 | 边界 | API /api/upload | 空 CSV 文件 | POST | 400「空文件」 | 通过（test_upload_empty_file） |
| TC15 | 边界 | API /api/upload | 只有 2 列的 CSV | POST | 400「缺少列」 | 通过（test_upload_missing_columns） |
| TC16 | 功能 | API /api/upload | 分层抽样 200 行合法 CSV | POST | 200，清洗后 200 行并落盘 | 通过（test_upload_valid） |
| TC17 | 边界 | API /api/upload | 极端不平衡 CSV（499:1） | POST | 400，分层切分拒绝 | 通过（curl 手工验证） |
| TC18 | 功能 | API /api/retrain | 已上传数据 | POST | 200，返回三模型指标与最优模型 | 通过（test_retrain） |
| TC19 | 功能 | API /api/export | 已有 1 条预测记录 | GET | 200，xlsx 可被 pandas 读回 | 通过（test_export_excel） |
| TC20 | 功能 | 前端闭环 | 浏览器打开首页 | 上传→分析→预测→导出 全流程 | 无报错，结果与离线一致 | 见 README 截图与验收记录 |
| TC21 | 功能 | 复现性 | 固定 seed=42 | 连续两次 python -m src.train | metrics.csv 完全一致 | 通过（diff 验证） |