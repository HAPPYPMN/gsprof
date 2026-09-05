"""Rebuild current Fig4 operands using the archived original aggregation function."""
from pathlib import Path
import argparse,math
import numpy as np
import pandas as pd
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
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    raw=pd.read_csv(root/'literature/ch4_four_stage_raw_master.csv',keep_default_na=False)
    result=aggregate(raw);expected=pd.read_csv(root/'data/fig6_four_stage_aggregate.csv',keep_default_na=False)
    assert list(zip(result.panel,result.point_id))==list(zip(expected.panel,expected.point_id))
    for k in ['x','y','x_min','x_max','y_min','y_max','n']:
        assert np.allclose(result[k].astype(float),expected[k].astype(float),rtol=1e-10,atol=1e-10),k
    a.output.parent.mkdir(parents=True,exist_ok=True);result.to_csv(a.output,index=False)
    print(f'PASS: {len(raw)} raw operand rows -> {len(result)} unchanged Fig4 points')
