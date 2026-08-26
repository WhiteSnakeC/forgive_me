# Dual Best Flow Package With Tuning Diffs

本包把交付算法拆成两套方案：

- `01_visual_best_realtime_flow_hybrid/`: 视觉最优、实时主线，适合展示和部署。
- `02_metric_best_comcnn_aligned_refiner/`: 指标最优、ComCNN first100 对齐版本，适合硬指标对比。
- `shared_framework/`: 两套方案共用的代码、模型定义。默认不散放权重。
- `references/comcnn_and_traditional/`: ComCNN/TGRS 历史输出、Matlab 指标脚本、参考论文和本地文件结构说明。
- `docs/`: 中文说明文档，其中 HTML 已内嵌展示图。
- `diffs/`: 相对原始 `RectD20260429.zip` 的源码差异清单和统一 diff。

关键入口：

```text
docs/安装配置指南.md
docs/两套算法逻辑与架构说明.md
docs/优化调参路线与失败分支记录.md
docs/相对原始RectD20260429代码改动说明.md
docs/效果展示_内嵌图片报告.html
diffs/initial_zip_vs_delivered_code_status.md
```

注意：ComCNN 本地没有推理耗时记录，只有 `ComCNN_20260423.mat` 的 100 条输出。因此本包只做 ComCNN 指标对齐，不伪造 ComCNN latency。

## 补充内容

本包增加：

```text
docs/优化调参路线与失败分支记录.md
docs/相对原始RectD20260429代码改动说明.md
diffs/initial_zip_vs_delivered_code_status.md
diffs/initial_zip_vs_delivered_code_status.json
diffs/initial_zip_vs_delivered_code.patch
```

源码对比结论：交付代码相对原始 zip 新增 51 个源码/测试/配置文件，同路径修改 0 个；核心变化集中在 `shared_framework/scripts/`、`shared_framework/ImageGeneration/baselines/residual_unet.py` 和 `shared_framework/ImageGeneration/Utils/CachedRadarDataset.py`。

## Weights And Middleware

按最终口径，包内只保留两个物理权重文件：

```text
01_visual_best_realtime_flow_hybrid/checkpoints/visual_best_realtime_flow_hybrid_weights.pt
02_metric_best_comcnn_aligned_refiner/checkpoints/metric_best_comcnn_aligned_refiner_weights.pt
```

视觉最优权重 bundle 内含 background Flow、peak Flow、residual anchor、line gate。指标最优权重 bundle 内含同一组 teacher/gate 权重和 refiner。

如果需要把 bundle 展开成脚本默认读取的 checkpoint 路径，运行：

```bash
runtime_helpers/extract_weight_bundles.py
```

`environment/` 包含 5090/4090 环境清单、requirements 和 setup 脚本快照。

`runtime_helpers/` 包含三个入口脚本：

```text
run_visual_best_eval.sh
run_metric_best_eval.sh
verify_package.sh
```

`tests/` 包含 pytest 回归测试快照。完整测试仍建议从包根目录用相对路径回到项目根目录执行：`cd ../..`。
