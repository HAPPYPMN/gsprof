# GSProf 论文复现分支

从仓库根目录运行，Python 3.9 或更高版本即可在 CPU 上重建论文表格。

```bash
git clone --branch paper --single-branch https://github.com/HAPPYPMN/gsprof.git
cd gsprof
python -m pip install -e .
gsprof paper
```

结果在 `build/matched/`。主表 5 对应 `sh3_layouts.csv`，五锚点 SH 时间与物理流量对应 `sh_ranges.csv`，五模式轨迹对应 `five_mode_routes.csv`。[数据、表格和复采说明](paper/matched/README.md)

当前稿件的离线复现入口为 [paper/README.md](paper/README.md)。输入记录、采集源码、后端 commit、计数器插桩位置和五幅实证图的生成命令均已随版本打包，不再依赖私有 survey artifact tree。

```bash
python scripts/check_paper_bundle.py
python scripts/rebuild_paper_records.py
python -m pip install -r requirements-paper.txt
python paper/scripts/aggregate_fig4.py --output build/fig4_aggregate.csv
python scripts/rebuild_paper.py --output-dir build/paper
```

当前导出包含六后端（含 Faster-GS）24视角、720次普通 Forward 计时、532条 NCU kernel 记录、320个参考视角及9600次计时，以及106个匹配条件、六个方法聚合。原始记录保留，阶段时间与单个排序 kernel、融合范围和独立 Forward 分开表示。实际 N_active 是投影后生成关联的集合；详见 [COUNTERS.md](paper/COUNTERS.md)。

意见6的公开材料见 [COVERAGE.md](paper/COVERAGE.md)：62篇逐篇证据编码、原文位置、适用性规则及各项 n/N。无需修改论文图9。复采依赖外部数据/模型及对应GPU环境；[COLLECT.md](paper/COLLECT.md) 提供说明。精确图像回归使用固定绘图库版本及 Calibri 字体。

历史接口 `gsprof demo` 与 `validate_real_records.py` 仍用于旧的外部目录结构；当前稿件请使用上述新入口。旧 tag 保留，CSV schema 仍为3.0。

## 引用

如果本项目对您的研究有所帮助，请引用：

```bibtex
@article{pei2026splats,
  title   = {From Splats to Silicon: Rethinking Computational Efficiency of 3DGS},
  author  = {Pei, Minnan and Dong, Qiwei and Zhou, Yihan and Li, Gang and Zhu, Yuchen and Zhao, Wenju and Long, Zhongtian and Wang, Siting and Wang, Peisong and Cheng, Jian},
  journal = {arXiv preprint arXiv:2609.06157},
  year    = {2026}
}
```
