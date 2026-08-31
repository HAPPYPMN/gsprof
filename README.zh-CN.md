# GSProf：3DGS Profiling 统一接口原型

GSProf 将当前综述项目中分散的 profiling 整理为一个适合开源的小工具。
它不负责在单一 Python 环境里强行安装所有 3DGS 仓库，而是统一后端实验完成
之后的记录、校验、聚合和绘图。

工具提供两种明确的数据契约：

- `profile`：逐视角记录驻留/活跃高斯、`N_pair`、`N_eval`、阶段时间、
  端到端时间、显存、DRAM/L2 流量和质量；
- `matched`：记录严格匹配的基线与优化配置，包括 `W_base/W_opt` 和
  `T_base/T_opt` 所需的原始量及比较边界。

核心功能只依赖 Python 标准库，绘图功能可选依赖 Matplotlib。

## 独立仓库自检

```powershell
python -m pip install -e ".[plot]"
python -m unittest discover -s tests -v
gsprof --help
```

公开仓库只包含接口、校验、转换、聚合、绘图、适配器契约和测试，不直接再分发
第三方仓库、数据集、训练模型或综述项目的完整冻结证据包。

## 配合论文冻结数据验收

当本仓库位于对应综述 artifact tree 的 `open_source/gsprof` 位置时，可运行：

```powershell
Set-Location open_source/gsprof
$env:PYTHONPATH = "src"
python -m gsprof demo --repo-root ../.. --output-dir build/demo
```

该命令会汇入：

- RTX 3090 的 320 条统一工作负载记录；
- Graphdeco、gsplat、FlashGS、StopThePop 和 Speedy-Splat 的 20 条同输入
  逐视角记录；
- FlashGS、HiGS、Local-GS、gsplat 和 CLM 的 98 条 matched condition；
- 5 个聚合点和一组 PDF/SVG/PNG 图。

这里的“汇入”不等于把论文汇报数据改称为本文复现。每条记录都保留
`paper-reported`、`survey-reproduced` 或 `imported` 标记、来源位置和计时边界。

## 作为论文开源贡献的合理定位

建议将 GSProf 描述为“可追溯的 3DGS workload/runtime profiling interchange
and synthesis toolkit”，而不是完整 benchmark suite。前者目前已经有真实数据、
多后端适配经验和端到端验收支撑；后者仍需要解决数据集/模型分发许可、统一安装、
更多 GPU 和训练/反向路径覆盖等问题。

公开发布前仍需作者选择许可证并检查第三方代码与数据许可，详见
[LICENSE_PENDING.md](LICENSE_PENDING.md) 和
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
