"""Regenerate the approved Faster-GS figure from frozen, auditable inputs."""
from pathlib import Path
import runpy, shutil, sys
ROOT=Path(__file__).resolve().parents[1]
BUNDLE=ROOT/"reproduction/fastergs_figures_20260905/fig6"
if __name__=="__main__":
    sys.path.insert(0,str(BUNDLE/"scripts"))
    runpy.run_path(str(BUNDLE/"scripts/build_axis_preview.py"),run_name="__main__")
    for ext in (".pdf",".png",".svg"):
        shutil.copy2(BUNDLE/"axis_r2/figures"/("fig_runtime_workload_execution_synthesis_5tiles_4x1_r1p3a"+ext),ROOT/"figures"/("fig_runtime_workload_execution_synthesis_5tiles_4x1_r1p3a"+ext))
