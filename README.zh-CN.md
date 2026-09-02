# GSProf：3DGS 工作负载 Profiling 接口

GSProf 是一个轻量的 3D Gaussian Splatting profiling 数据交换与分析工具。
它将不同后端产生的记录转换为两类可移植 CSV：

- `profile`：逐视角物理工作量、规范阶段时间、端到端时间、数据流量、
  显存占用和质量；
- `matched`：在相同输入与计时范围下配对的 baseline/optimized 工作量和
  执行时间。

核心包只依赖 Python 标准库。

## 工作负载与阶段定义

GSProf 统一使用四个阶段：

1. **Projection（投影）**：将活跃 Gaussian 投影到屏幕空间，并生成
   Gaussian--tile association；
2. **Sorting（排序）**：对 association 排序并形成图块消费的区间；
3. **Blending（混合）**：执行逐像素 Gaussian 求值和 alpha compositing；
4. **Backward（反向传播）**：在训练或在线优化中传播并聚合梯度。

`Forward` 表示完整的 Projection--Sorting--Blending 路径。Association
generation 是 Projection 内的操作；list/task organization 是实现机制，
不是额外阶段。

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

仓库地址：<https://github.com/HAPPYPMN/gsprof>。

## 许可证

GSProf 采用 [MIT License](LICENSE)。第三方软件和数据仍遵循各自的许可证与
分发条款。
