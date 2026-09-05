# GSProf：3DGS 工作负载 Profiling 接口

GSProf 是一个轻量的 3D Gaussian Splatting profiling 数据交换与分析工具。
它将不同后端产生的记录转换为两类可移植 CSV：

- `profile`：逐视角物理工作量、规范阶段时间、端到端时间、数据流量、
  显存占用和质量；
- `matched`：在相同输入与计时范围下配对的 baseline/optimized 工作量和
  执行时间。

核心包只依赖 Python 标准库。

## 工作负载与阶段定义

GSProf 保留三个前向阶段：

1. **Projection（投影）**：可见性检查、投影、属性与 footprint 计算；
2. **Sorting（排序）**：association prefix scan、records/key 生成、排序和 tile range 构建；
3. **Blending（混合）**：候选遍历、response/alpha 计算、贡献检查、颜色累积和提前终止。

`Backward` 仅包含梯度计算与归约；optimizer、densification 和 pruning 属于
`Update`。`Forward` 使用完整渲染调用的独立计时，不由阶段中位数相加得到。

Reference renderer 的 `pair_scan` 和 `pair_materialize` 均计入 Sorting。
有逐次记录时，先在每次重复内求阶段总时间，再计算中位数与 p95。
只有操作中位数时，Sorting 中位数保持不可用，操作中位数之和另列字段。
单独 sorting kernel 时间不能当作完整 Sorting 时间。融合 kernel 保留联合范围，
不估算分摊。NCU replay 的 `ncu_*` 字段与正常运行阶段和 Forward 计时分开。

工作负载计数包括 `N_resident`、`N_active`、`N_pair`、`N_candidate`、
`N_eval` 和 `N_blend`。不可用指标保持为空，不以零替代。

## 安装与测试

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
gsprof --help
```

常用命令：

```bash
gsprof normalize --kind workload-3090 --input INPUT.csv --output profiles.csv
gsprof normalize --kind same-input-backends --input INPUT.csv --output profiles.csv
gsprof normalize --kind localgs-matched --input INPUT.csv --output matched.csv
gsprof normalize --kind runtime-synthesis --input INPUT.csv --output matched.csv
gsprof validate --schema auto matched.csv
gsprof aggregate --input matched.csv --output aggregate.csv
gsprof catalog --repo-root PATH_TO_SURVEY_ARTIFACTS
```

## 重建论文记录

当 GSProf 位于论文 artifact tree 的 `open_source/gsprof` 目录时，运行：

```powershell
$env:PYTHONPATH = "src"
python -m gsprof demo --repo-root ../.. --output-dir build/demo
```

该命令生成 340 条 profile 记录、98 条 matched condition、5 条聚合结果和
输入路径报告。每条记录保留来源类型与定位信息；matched 记录同时保留输入、
baseline、optimized 配置和计时范围。

Reference 原始计时自动从输入目录旁的 `../profiles/RUN_ID/timing_raw.csv`
读取，也可指定 `--timings-root`；NCU launch 明细默认读取输入旁的
`ncu_kernel_raw_normalized.csv`，也可指定 `--kernels`。显式路径缺失时报错。

v0.3.0 使用 schema 3.0，字段定义及迁移见 [ARCHITECTURE](docs/ARCHITECTURE.md)。
运行 `python scripts/validate_real_records.py --repo-root ../..` 和
`python scripts/plot_stage_validation.py` 重建仓库内的 `validation/` 与 `figures/`。
原始测量文件只读，论文正文、数据和图表均不由这些脚本改写。
绘图额外依赖可用 `python -m pip install -e ".[plots]"` 安装。

仓库地址：<https://github.com/HAPPYPMN/gsprof>。

## 许可证

GSProf 采用 [MIT License](LICENSE)。第三方软件和数据仍遵循各自的许可证与
分发条款。
