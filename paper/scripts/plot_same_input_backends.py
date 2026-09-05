"""Regenerate the approved Faster-GS figure from frozen, auditable inputs."""
from pathlib import Path
import runpy, shutil, sys
ROOT=Path(__file__).resolve().parents[1]
BUNDLE=ROOT/"reproduction/fastergs_figures_20260905/fig8"
if __name__=="__main__":
    sys.path.insert(0,str(BUNDLE/"scripts"))
    runpy.run_path(str(BUNDLE/"scripts/build_stage_figure.py"),run_name="__main__")
    for ext in (".pdf",".png",".svg"):
        shutil.copy2(BUNDLE/"stage_r3/figures"/("fig_same_input_backend_realization"+ext),ROOT/"figures"/("fig_same_input_backend_realization"+ext))
