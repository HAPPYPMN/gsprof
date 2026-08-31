# 当前 profiling 开源化评估

## 结论

当前材料足以支撑一个小而完整的开源工具，最合适的贡献定位是：

> 面向 3DGS 系统研究的、证据可追溯的 profiling 数据交换、校验与
> matched-baseline 综合工具。

目前不宜把它称为“统一复现所有 3DGS 方法的 benchmark suite”。已有实验
覆盖的后端和指标已经较丰富，但第三方仓库之间仍存在 CUDA/PyTorch ABI、模型
格式、计时边界、计数语义和许可证差异。

## 已经能够统一的内容

| 能力 | 当前材料 | GSProf 接口 |
|---|---|---|
| 分层 workload | `N_resident/N_active/N_pair/N_candidate/N_eval/N_blend` | `profile` schema |
| 阶段与端到端时间 | preprocess、association、sort、raster、E2E | `profile` schema |
| 数据移动与显存 | NCU DRAM/L2、peak allocated/reserved | `profile` schema |
| 质量门槛 | PSNR、SSIM、LPIPS | `profile` schema |
| 匹配基线综合 | `W_base/W_opt` 与 `T_base/T_opt` | `matched` schema + aggregate |
| 证据分级 | 论文汇报、本文复现、其他导入 | `evidence_type` |
| 追溯 | commit、source locator、matched boundary、manifest/hash | catalog + adapter bundle |

## 已接入的真实数据

- 统一 RTX 3090 工作负载实验：320 条逐视角记录；
- 五后端同输入实验：20 条逐后端/视角记录；
- runtime matched synthesis：98 条 condition、5 个聚合工作；
- Local-GS 专用 matched normalizer；
- tile granularity、NCU、quantitative evidence audit 已登记在管线目录中。

这里的数字来自本项目现有冻结 CSV；工具不会把论文汇报数据伪装成复现实验。

## 仍需保留的发布阻塞

1. 正式许可证尚未选择；
2. 第三方仓库、补丁、数据集和 checkpoint 的再分发许可需要逐项确认；
3. 目前没有 GPU CI，CUDA 捕获层只能由固定服务器或人工 runner 验收；
4. 训练/反向 profiling 尚未形成与 forward 同等成熟的统一数据集；
5. 精确 per-tile 数组仍由专用分析器管理，尚未纳入通用 CSV schema。

这些阻塞不影响工具作为论文 artifact 随仓库发布，但会影响将其包装成独立、
一键安装且自动覆盖所有后端的通用 benchmark。

