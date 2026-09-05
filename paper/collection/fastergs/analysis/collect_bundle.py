import hashlib,json,subprocess,tarfile
from pathlib import Path
root=Path('/data/peiminnan/gsprof-new-baselines-20260905/fastergs')
assert (root/'results/TIMINGS_DONE').exists()
assert (root/'results/NCU_DONE').exists()
files=[]
for folder in ['scripts','logs','results','ncu','analysis']:
    for path in (root/folder).rglob('*'):
        if path.is_file() and path.suffix in ['.py','.sh','.log','.json','.csv','.ppm']:files.append(path)
checksums=[]
for path in files:
    checksums.append(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+str(path.relative_to(root)))
(root/'MEASUREMENT_SHA256SUMS.txt').write_text('\n'.join(checksums)+'\n')
env={}
for name,cmd in [('gpu',['nvidia-smi','--query-gpu=index,uuid,name,driver_version,memory.total','--format=csv']),('ncu',['/usr/local/cuda-12.1/bin/ncu','--version']),('compiler',['/data/peiminnan/cuda-11.8/bin/nvcc','--version']),('commit',['git','-C',str(root/'upload/source'),'rev-parse','HEAD']),('source_diff_ignore_eol',['git','-C',str(root/'upload/source'),'diff','--ignore-space-at-eol','--stat'])]:
    r=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);env[name]={'command':cmd,'exit_code':r.returncode,'output':r.stdout}
env['large_gradient_snapshots_retained_on_server']=[{'path':str(p),'bytes':p.stat().st_size} for p in (root/'results').glob('*/gradient_update_view0.pt')]
(root/'provenance.json').write_text(json.dumps(env,indent=2))
with tarfile.open(root/'measurement_bundle.tar.gz','w:gz') as tar:
    for path in files+[root/'MEASUREMENT_SHA256SUMS.txt',root/'provenance.json']:
        tar.add(path,arcname=str(path.relative_to(root)))
print('bundle',len(files),'files',(root/'measurement_bundle.tar.gz').stat().st_size,'bytes')
