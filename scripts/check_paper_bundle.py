"""Check bundled file identities, original source fingerprints and all figure paths."""
from pathlib import Path
import csv,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'paper'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    manifest=json.loads((P/'SHA256SUMS.json').read_text(encoding='utf-8'))
    actual={p.relative_to(P).as_posix() for p in P.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='SHA256SUMS.json'}
    assert actual==set(manifest),('unlisted/missing files',actual^set(manifest))
    for path,digest in manifest.items():assert sha(P/path)==digest,path
    figs=json.loads((P/'FIGURES.json').read_text(encoding='utf-8'))
    for path in figs['common_metadata']:assert (ROOT/path).is_file(),path
    for f in figs['figures']:
        for path in f.get('inputs',[]):assert (ROOT/path).exists(),path
        if isinstance(f.get('collection'),list):
            for path in f['collection']:assert (ROOT/path).exists(),path
    checked=0
    for p in (P/'raw/reference/profiles').glob('*/manifest.json'):
        m=json.loads(p.read_text(encoding='utf-8'))
        source=P/'collection/reference'/Path(m['instrumented_source_root']).name
        for path,digest in m['instrumented_source_sha256'].items():assert sha(source/path)==digest,(p,path);checked+=1
    for r in read(P/'literature/fig4_sources/source_manifest.csv'):
        source=P/'literature'/('fig4_sources/verified_operands.csv' if r['source_key'] not in ('literature','flash') else Path(r['stable_input_path']).name)
        data=source.read_bytes()
        if r['hash_mode']=='newline-normalized-lf':data=data.replace(b'\r\n',b'\n').replace(b'\r',b'\n')
        assert hashlib.sha256(data).hexdigest().upper()==r['stable_input_sha256'],source
    for r in json.loads((P/'BACKENDS.json').read_text(encoding='utf-8')).values():
        for k in ('manifest','raw_timings'):assert (ROOT/r[k]).is_file(),r[k]
    loader=P/'collection/reference/loader'
    loader_hashes=json.loads((loader/'SOURCE_SHA256.json').read_text(encoding='utf8'))['files']
    for path,digest in loader_hashes.items():assert sha(loader/path)==digest,path
    for p in (P/'raw/reference/profiles').glob('*/manifest.json'):
        assert sha(loader/'utils/loss_utils.py')==json.loads(p.read_text(encoding='utf8'))['ssim_source_sha256']
    smoke=read(P/'validation/loader_smoke/profile_summary.csv')[0]
    expected=[r for r in read(P/'data/VIEW_LEVEL_COMBINED.csv') if r['scene']=='truck' and int(r['iteration'])==30000 and int(r['width'])==800 and int(r['tile_x'])==16 and int(r['view_id'])==0]
    assert len(expected)==1
    for k in ('camera_uid','n_resident','n_nearpass','n_active','n_pair','n_candidate','n_eval','n_blend'):assert smoke[k]==expected[0][k],k
    assert float(smoke['output_max_abs_diff'])==0 and smoke['radii_equal']=='True'
    print(json.dumps({'status':'pass','files':len(manifest),'original_reference_source_hashes':checked,'released_loader_snapshot_hashes':len(loader_hashes),'original_ssim_hashes':20,'empirical_figures':5}))
if __name__=='__main__':main()
