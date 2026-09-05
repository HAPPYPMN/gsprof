"""Build the audited four-stage Fig. 5 evidence tables and figure.

Every derived point is regenerated from pinned paper operands or the pinned
FlashGS raw table.  This script intentionally does not infer missing values.
"""
from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
TPDS_DATA = ROOT.parent / "3dgs-survey-tpds/data/fig6_four_stage_aggregate.csv"
DATA = ROOT / "experiments/quantitative_synthesis/data"
FIG = ROOT / "experiments/quantitative_synthesis/figures"
AUDIT = ROOT / "experiments/quantitative_synthesis/audit"
SOURCE_DIR = ROOT / "experiments/quantitative_synthesis/candidates/fig5_four_stage_sources"
SOURCE_MANIFEST = SOURCE_DIR / "source_manifest.csv"
VERIFIED_OPERANDS = SOURCE_DIR / "verified_operands.csv"


def sha(path: Path, mode: str = "bytes") -> str:
    data = path.read_bytes()
    if mode == "newline-normalized-lf":
        data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    elif mode != "bytes":
        raise ValueError(f"unsupported hash_mode: {mode}")
    return hashlib.sha256(data).hexdigest().upper()


def load_sources() -> dict[str, dict[str, str]]:
    with SOURCE_MANIFEST.open(encoding="utf-8", newline="") as handle:
        rows = {row["source_key"]: row for row in csv.DictReader(handle)}
    assert set(rows) == {"literature", "flash", "hac", "flux", "mobile", "flod", "hier"}
    for key, row in rows.items():
        path = ROOT / row["stable_input_path"]
        assert path.is_file(), f"missing stable source input: {path}"
        actual = sha(path, row["hash_mode"])
        assert actual == row["stable_input_sha256"], f"source identity drift: {key}: {actual}"
    return rows


SOURCES = load_sources()


def source_path(key: str) -> Path:
    return ROOT / SOURCES[key]["stable_input_path"]


def raw_row(panel, point, source, locator, baseline, target, x0, x1, y0, y1,
            q0="", q1="", unit_x="", unit_y="FPS", status="matched-production-solid", notes="",
            dataset="", scene="", aggregation="", platform="", backend="",
            resolution="", timing_scope="", quality_notes=""):
    source_record = SOURCES[source]
    provenance = []
    if source_record["official_url"]:
        provenance.append(f"official URL {source_record['official_url']}")
    if source_record["pdf_sha256"]:
        provenance.append(f"primary PDF SHA256 {source_record['pdf_sha256']}")
    if notes:
        provenance.append(notes)
    return dict(panel=panel, point_id=point, source_key=source,
                source_path=source_record["stable_input_path"],
                source_sha256=source_record["stable_input_sha256"], locator=locator,
                baseline_label=baseline, target_label=target,
                baseline_x=x0, target_x=x1, x_unit=unit_x,
                baseline_speed=y0, target_speed=y1, speed_unit=unit_y,
                baseline_psnr=q0, target_psnr=q1,
                quality_point=(f"PSNR {q0}->{q1} dB" if q0 != "" else "not reported/matched"),
                quality_notes=quality_notes, dataset=dataset, scene=scene,
                aggregation=aggregation, hardware_platform=platform, backend=backend,
                resolution=resolution, timing_scope=timing_scope,
                evidence_status=status, notes="; ".join(provenance))


def build_raw() -> pd.DataFrame:
    lit = pd.read_csv(source_path("literature"), dtype=str).set_index("evidence_id")
    rows = []
    def from_lit(panel, point, xid, yid, quality_notes="matched identity inherited from verified literature rows"):
        x, y = lit.loc[xid], lit.loc[yid]
        assert x.source_sha256 == y.source_sha256 and x.dataset_scene == y.dataset_scene
        dataset_name = x.dataset_scene.lower()
        aggregation = ("all evaluated scenes" if dataset_name == "all evaluated scenes" else
                       "paper aggregate" if "aggregate" in dataset_name else "single scene")
        rows.append(raw_row(panel, point, "literature", f"{x.primary_locator}; {y.primary_locator}",
                            x.baseline, x.method, x.baseline_value, x.raw_value,
                            y.baseline_value, y.raw_value, unit_x=x.unit,
                            notes=f"primary PDF {x.source_path}; SHA256 {x.source_sha256}",
                            dataset=x.dataset_scene, scene=x.dataset_scene,
                            aggregation=aggregation,
                            platform=(x.platform if pd.notna(x.platform) and x.platform else "not stated"), backend="paper implementation",
                            resolution=(x.resolution if pd.notna(x.resolution) and x.resolution else "not stated"), timing_scope=y.measurement_scope,
                            quality_notes=quality_notes))
    from_lit("a", "RMF", "E-RMF-STORE", "E-RMF-FPS")
    from_lit("a", "Compact3DGS", "E-COMPACT-STORE", "E-COMPACT-FPS")
    from_lit("a", "LightGaussian", "E-LIGHT-STORE", "E-LIGHT-FPS")
    from_lit("a", "PUP+Vectree", "E-PUPV-STORE", "E-PUPV-FPS",
             "Table 3 PSNR 27.47->24.93 dB (delta -2.54 dB); included as a same-source matched point, not a near-quality claim")
    from_lit("b", "RMF", "E-RMF-GAUSS", "E-RMF-FPS")
    from_lit("b", "Compact-Playroom", "E-COMPACT-GAUSS-PLAY", "E-COMPACT-FPS-PLAY")
    from_lit("b", "Compact-Bonsai", "E-COMPACT-GAUSS-BONSAI", "E-COMPACT-FPS-BONSAI")
    from_lit("b", "PUP", "E-PUP-GAUSS", "E-PUP-FPS")
    from_lit("b", "Speedy-Splat", "E-SPEEDY-GAUSS", "E-SPEEDY-FPS")
    verified = pd.read_csv(VERIFIED_OPERANDS, dtype=str, keep_default_na=False)
    assert len(verified) == 20 and set(verified.source_key) == {"hac", "flux", "mobile", "flod", "hier"}
    for _, r in verified.iterrows():
        rows.append(raw_row(
            r.panel, r.point_id, r.source_key, r.locator, r.baseline_label, r.target_label,
            r.baseline_x, r.target_x, r.baseline_speed, r.target_speed,
            r.baseline_psnr, r.target_psnr, r.x_unit, r.speed_unit, r.evidence_status,
            r.notes, r.dataset, r.scene, r.aggregation, r.hardware_platform, r.backend,
            r.resolution, r.timing_scope, r.quality_notes,
        ))
    flash=pd.read_csv(source_path("flash"),dtype=str)
    assert len(flash)==44 and flash.condition_id.nunique()==11 and flash.implementation.nunique()==4
    for _,r in flash.iterrows():
        rows.append(raw_row("d",f"{r.implementation}-{r.condition_id}","flash",f"{r.fps_primary_locator}; {r.pair_primary_locator}",r.baseline_implementation,r.implementation,r.baseline_pair_count,r.configuration_pair_count,r.baseline_avg_fps,r.avg_fps,"","","maximum Gaussian-tile associations",status="raw-for-matched-production-aggregate",notes="same pretrained model; same scene-resolution condition; x is the Table 3 per-condition maximum association count and y is the Table 1 average FPS, not a per-view joint measurement",dataset=r.dataset,scene=r.scene,aggregation="single scene-resolution condition",platform="paper evaluation platform; not stated in Tables 1/3",backend=r.implementation,resolution=r.resolution,timing_scope="Table 1 average rendering FPS",quality_notes="shared pretrained model; quality not re-normalized in this association panel"))
    out=pd.DataFrame(rows)
    pup_vectree = out.point_id.eq("PUP+Vectree")
    out.loc[pup_vectree,"quality_point"] = "PSNR 27.47->24.93 dB (delta -2.54 dB)"
    out["quality_notes"] = out["quality_notes"].replace("", "quality endpoint unavailable in this matched operand row; no quality inference")
    assert len(out)==73
    return out


def aggregate(raw: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    def ident(s):
        s=s.fillna("not stated")
        one=s.iloc[0]
        return dict(dataset="; ".join(dict.fromkeys(s.dataset)), scene="; ".join(dict.fromkeys(s.scene)), aggregation=one.aggregation,
                    hardware_platform=one.hardware_platform, backend="; ".join(dict.fromkeys(s.backend)), resolution="; ".join(dict.fromkeys(s.resolution)),
                    timing_scope=one.timing_scope, quality_point="; ".join(dict.fromkeys(s.quality_point)), quality_notes="; ".join(x for x in dict.fromkeys(s.quality_notes) if x))
    for _,r in raw[raw.panel.isin(["a","b"])].iterrows():
        if r.x_unit=="percent_of_baseline": x=100-float(r.target_x)
        else: x=(float(r.baseline_x)/float(r.target_x) if r.panel=="a" else (1-float(r.target_x)/float(r.baseline_x))*100)
        rows.append(dict(panel=r.panel,point_id=r.point_id,x=x,y=float(r.target_speed)/float(r.baseline_speed),x_min=x,x_max=x,y_min=float(r.target_speed)/float(r.baseline_speed),y_max=float(r.target_speed)/float(r.baseline_speed),quality_delta=(float(r.target_psnr)-float(r.baseline_psnr) if r.target_psnr!="" else ""),status=r.evidence_status,n=1,formula="storage: baseline/target; count: (1-target/baseline)*100; speed: target/baseline",**ident(pd.DataFrame([r]))))
    for _,r in raw[(raw.panel=="c") & raw.point_id.str.startswith("FLoD") & (raw.evidence_status!="excluded")].iterrows():
        x=(1-float(r.target_x)/float(r.baseline_x))*100; y=float(r.target_speed)/float(r.baseline_speed)
        rows.append(dict(panel="c",point_id=r.point_id,x=x,y=y,x_min=x,x_max=x,y_min=y,y_max=y,quality_delta=float(r.target_psnr)-float(r.baseline_psnr),status=r.evidence_status,n=1,formula="(1-working_set/baseline_working_set)*100; target_FPS/baseline_FPS",**ident(pd.DataFrame([r]))))
    for tau in (2,3):
        s=raw[(raw.panel=="c") & raw.point_id.str.startswith(f"Hier-tau{tau}-")]
        xr=np.array([float(a)/float(b) for a,b in zip(s.target_x,s.baseline_x)])
        yr=np.array([float(a)/float(b) for a,b in zip(s.target_speed,s.baseline_speed)])
        xvals=(1-xr)*100
        rows.append(dict(panel="c",point_id=f"Hier-tau{tau}",x=(1-math.exp(np.log(xr).mean()))*100,y=math.exp(np.log(yr).mean()),x_min=xvals.min(),x_max=xvals.max(),y_min=yr.min(),y_max=yr.max(),quality_delta="",status="contextual-hollow",n=4,formula="four-path geometric mean of retained-working-set ratio and FPS ratio; raw min-max",**ident(s)))
    rng=np.random.default_rng(20260830)
    for impl,s in raw[raw.panel=="d"].groupby("target_label",sort=False):
        xr=np.array([float(a)/float(b) for a,b in zip(s.target_x,s.baseline_x)]); yr=np.array([float(a)/float(b) for a,b in zip(s.target_speed,s.baseline_speed)])
        xv=(1-xr)*100; y=math.exp(np.log(yr).mean())
        boot=np.exp(np.log(yr[rng.integers(0,len(yr),(200000,len(yr)))]).mean(axis=1))
        rows.append(dict(panel="d",point_id=impl,x=(1-math.exp(np.log(xr).mean()))*100,y=y,x_min=xv.min(),x_max=xv.max(),y_min=yr.min(),y_max=yr.max(),quality_delta="",status="matched-production-solid",n=len(s),formula=f"11-condition geometric mean; raw min-max; x from Table 3 per-condition maximum associations; y from Table 1 average FPS; same condition but not per-view joint; bootstrap seed 20260830, B=200000, 95% CI [{np.quantile(boot,.025):.6f},{np.quantile(boot,.975):.6f}]",**ident(s)))
    out=pd.DataFrame(rows)
    assert set(out[out.panel=="d"].point_id)=={"gsplat","AdRGS-AABB","FlashGS-Pre","FlashGS-Full"}
    return out


def write_audit(raw,agg):
    ledger=pd.DataFrame([
      ["Compressed3DGS","a","excluded","storage and FPS endpoints splice Mip-NeRF360 aggregate with Bicycle/Bonsai"],
      ["LightGaussian","b","pending/excluded","count and speed endpoints do not form the required matched identity"],
      ["FLoD selective 5/4/3 and 4/3/2","c","included-separate-quality-marker","same-source matched endpoints; delta PSNR -0.42/-1.27 dB is encoded separately from marker fill"],
      ["FLoD selective 3/2/1","c","excluded","delta PSNR -3.68 dB"],
      ["FLoD Table 4 SmallCity","c","excluded","#G is max-view while FPS is an average"],
      ["MetaSapiens digitization","c","excluded","approximate extraction; no exact matched endpoint"],
      ["Hierarchical tau2/tau3","c","contextual-hollow","full-path matched quality is not reported; tau1 is not vanilla 3DGS"],
      ["AdRGS-Full","d","excluded","retrained model identity differs"],
    ],columns=["item","panel","decision","reason"])
    ledger.to_csv(AUDIT/"fig5_four_stage_inclusion_ledger.csv",index=False,lineterminator="\n")
    (AUDIT/"FIG5_FOUR_STAGE_OPTIONAL_124.md").write_text("""# Fig. 5 optional 124 confirmation\n\nNo 124 run is required for the production figure. If later confirmation is authorized, freeze one model/checkpoint, dataset and ordered views, image size, backend commit, warm-up/repeat counts, CUDA-event forward timing, active/working-set definition, Gaussian--tile counter definition, quality metric and failure policy before execution. Do not replace paper-derived points silently.\n""",encoding="utf-8")


def plot(agg):
    FIG.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,4,figsize=(7.2,2.92))
    labels={"a":"(a) Stored bytes","b":"(b) Primitive count","c":"(c) View working set","d":"(d) Screen-space pairs"}
    xlabels={"a":"Stored-size compression (×)","b":"Gaussian-count reduction (%)","c":"Working-set reduction (%)","d":"Association-count reduction (%)"}
    colors={"a":"#4477AA","b":"#228833","c":"#AA3377","d":"#EE7733"}
    short={"Compact3DGS":"C3DGS","LightGaussian":"Light","PUP+Vectree":"PUP+V","HAC++-low":"HAC-L","HAC++-high":"HAC-H","Flux-vs-no-densify":"Flux-D","Flux-vs-no-prune":"Flux-P","Mobile-neural-quant":"Mobile-NQ","Compact-Playroom":"C3DGS-P","Compact-Bonsai":"C3DGS-B","Speedy-Splat":"Speedy","Flux-prune":"Flux","Mobile-tau0.2":"Mobile-τ.2","FLoD-543":"FLoD-543","FLoD-432":"FLoD-432","Hier-tau2":"Hier-τ2","Hier-tau3":"Hier-τ3","AdRGS-AABB":"AdRGS","FlashGS-Pre":"FGS-Pre","FlashGS-Full":"FGS-Full"}
    offsets={
      ("a","RMF"):(5,12),("a","Compact3DGS"):(-22,10),("a","LightGaussian"):(-14,17),("a","PUP+Vectree"):(4,7),("a","HAC++-low"):(8,-7),("a","HAC++-high"):(-30,-2),("a","Flux-vs-no-densify"):(4,-15),("a","Flux-vs-no-prune"):(5,10),("a","Mobile-neural-quant"):(7,11),
      ("b","RMF"):(5,11),("b","Compact-Playroom"):(5,12),("b","Compact-Bonsai"):(-32,30),("b","PUP"):(4,10),("b","Speedy-Splat"):(4,-14),("b","HAC++-low"):(5,-9),("b","HAC++-high"):(-29,-16),("b","Flux-prune"):(-5,18),("b","Mobile-tau0.2"):(8,16),
      ("c","FLoD-543"):(4,-14),("c","FLoD-432"):(4,-14),("c","Hier-tau2"):(4,7),("c","Hier-tau3"):(4,-14),
      ("d","gsplat"):(4,6),("d","AdRGS-AABB"):(5,-14),("d","FlashGS-Pre"):(5,-14),("d","FlashGS-Full"):(5,8)}
    codes={"a":{k:f"A{i}" for i,k in enumerate(["RMF","Compact3DGS","LightGaussian","PUP+Vectree","HAC++-low","HAC++-high","Flux-vs-no-densify","Flux-vs-no-prune","Mobile-neural-quant"],1)},"b":{k:f"B{i}" for i,k in enumerate(["RMF","Compact-Playroom","Compact-Bonsai","PUP","Speedy-Splat","HAC++-low","HAC++-high","Flux-prune","Mobile-tau0.2"],1)}}
    for ax,p in zip(axes,"abcd"):
        s=agg[agg.panel==p]
        ax.axhline(1,color="#999",lw=.7,ls="--")
        for _,r in s.iterrows():
            hollow="hollow" in r.status
            ax.errorbar(r.x,r.y,xerr=[[r.x-r.x_min],[r.x_max-r.x]],yerr=[[r.y-r.y_min],[r.y_max-r.y]],fmt="none",ecolor=colors[p],alpha=.45,lw=.8,capsize=2)
            marker="D" if str(r.point_id).startswith("FLoD") else "o"
            ax.scatter(r.x,r.y,s=35,marker=marker,facecolor="white" if hollow else colors[p],edgecolor=colors[p],linewidth=.9,zorder=3)
            off=offsets[(p,r.point_id)]
            label=codes[p][r.point_id] if p in codes else short.get(r.point_id,r.point_id)
            ax.annotate(label,(r.x,r.y),xytext=off,textcoords="offset points",fontsize=5.4,arrowprops=dict(arrowstyle="-",lw=.35,color="#777"))
        ax.set_title(labels[p],loc="left",fontsize=9)
        ax.set_xlabel(xlabels[p],fontsize=7.5); ax.set_ylabel("Matched rendering speedup (×)",fontsize=7.5)
        ax.tick_params(labelsize=7); ax.grid(color="#eee",lw=.5); ax.spines[["top","right"]].set_visible(False)
    axes[0].set_xscale("log"); axes[3].set_yscale("log",base=2)
    axes[0].set_ylim(.50,6.25); axes[1].set_ylim(.50,7.35)
    fig.text(.5,.125,"A1 RMF · A2 C3DGS · A3 Light · A4 PUP+V · A5/A6 HAC-L/H · A7/A8 Flux-D/P · A9 Mobile-NQ",ha="center",fontsize=5.15)
    fig.text(.5,.090,"B1 RMF · B2/B3 C3DGS-P/B · B4 PUP · B5 Speedy · B6/B7 HAC-L/H · B8 Flux · B9 Mobile-τ.2",ha="center",fontsize=5.15)
    fig.text(.5,.052,"● same-source matched production · ○ contextual/quality-unmatched · ◆ FLoD: ΔPSNR -0.42/-1.27 dB",ha="center",fontsize=5.05)
    fig.text(.5,.017,"Panel (d): x = Table 3 per-condition maximum associations; y = Table 1 average FPS; not per-view joint.",ha="center",fontsize=5.05)
    fig.tight_layout(rect=(0,.22,1,1))
    for ext in ("pdf","svg","png"):
        fig.savefig(FIG/f"fig_ch4_four_stage_workload.{ext}",dpi=300,bbox_inches="tight")
    svg=FIG/"fig_ch4_four_stage_workload.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8")
    plt.close(fig)


def main():
    DATA.mkdir(exist_ok=True); AUDIT.mkdir(exist_ok=True)
    raw=build_raw(); agg=aggregate(raw)
    raw.to_csv(DATA/"ch4_four_stage_raw_master.csv",index=False,lineterminator="\n")
    agg.to_csv(DATA/"ch4_four_stage_aggregate.csv",index=False,lineterminator="\n")
    if TPDS_DATA.parent.exists():
        agg.to_csv(TPDS_DATA,index=False,lineterminator="\n")
    write_audit(raw,agg); plot(agg)
    print(f"raw={len(raw)} aggregate={len(agg)}")

if __name__=="__main__": main()
