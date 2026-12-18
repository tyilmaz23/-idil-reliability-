"""Shared CPU inference, integrity checks and calendar definitions."""
from pathlib import Path
import argparse,sys,os,hashlib,json,datetime,time,zipfile,io,csv,traceback
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from contextlib import contextmanager
from functools import lru_cache
if __name__ in ('__main__','__mp_main__'):sys.modules['run_ress']=sys.modules[__name__]
ROOT=Path(__file__).resolve().parent
os.environ['CUDA_VISIBLE_DEVICES']=''
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','LIQUID_SURVIVAL_CPU_THREADS'):
    os.environ[var]='1'
import numpy as np
BASE=ROOT.parent
RAW=BASE/'data'
W=BASE/'work'
TGT='ST8000NM0055'
def read(p):return json.loads(p.read_bytes())
SRC=read(ROOT/'sources.json')
MODELS=SRC['models']
MAIN=[a+'_s'+str(s) for a in ['idil','gru'] for s in [13,43,44]]
GRIDS=[q+'_'+v for q in ['Q2','Q3'] for v in ['spread00','spread10','spread20','sync04','sync14','sync24']]
SYN=['synthetic_apr','synthetic_aug']
REAL='transition'
STAGES=GRIDS+[REAL]+SYN
AGES=[0,30,60,87,88,89,90,91,97,105,120,150]
OFFSETS=[-1,0,7,30,60,87,88,89,90,91,97,105,120,150,180]
def plans(g):
    if g in SYN:return ['clean']+['drop_'+str(d) for d in AGES]+['restore_first','masked']
    return ['clean','h24','h12','h18','empirical','hold','masked']
def panel(g):return MAIN+(sorted(set(MODELS)-set(MAIN)) if g not in GRIDS or g.endswith('spread00') else [])
def jobs():return [(g,k) for g in STAGES for k in panel(g)]
def require(test,msg):
    if not test:raise RuntimeError(msg)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):
    require(p.is_file(),'Missing file '+str(p))
    require(sha(p)==h,'Identity mismatch '+str(p))
def commit(tmp,p):
    for i in range(12):
        try:os.replace(tmp,p);return
        except PermissionError:
            if i==11:raise
            time.sleep(.15*(i+1))
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp'+str(os.getpid()))
    tmp.write_text(json.dumps(v,ensure_ascii=True,allow_nan=False,sort_keys=True,indent=1),encoding='utf8')
    commit(tmp,p)
def save(p,**kw):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.part'+str(os.getpid()))
    with tmp.open('wb') as out:np.savez(out,**kw)
    commit(tmp,p)
def load(p):
    with np.load(p,allow_pickle=False) as a:return {k:a[k] for k in a.files}
def progress(stage,**kw):
    print(stage,kw,flush=True)
    write(W/'state.json',dict(stage=stage,**kw))
def table(p,rows):
    require(len(rows)>0,p.name+' empty')
    fields=list(dict.fromkeys(k for r in rows for k in r))
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=fields);w.writeheader();w.writerows(rows)
    p.write_bytes(buf.getvalue().encode('utf8'))
def runtime():
    global ENV
    if 'ENV' not in globals():
        from cpu_runtime import configure_cpu
        ENV=configure_cpu(1)
    return ENV
def days():return [(datetime.date(2025,10,1)+datetime.timedelta(days=k)).isoformat() for k in range(365)]
def network(k):
    import torch
    from liquid_survival.training import _build_network
    r=MODELS[k];p=BASE/'weights'/(k+'.pt')
    check(p,r['sha256'])
    net=_build_network(r['model'],read(ROOT/'manifest.json'),r['config'])
    net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True)
    net.cpu().eval().requires_grad_(False)
    return net
def env_worker():
    runtime()
    import torch
    torch.set_grad_enabled(False)
    torch.manual_seed(1218)
    torch.set_num_threads(1)
def datafile(g):return W/'prepared'/(g+'.npz')
def result(g,k):return W/'results'/(g+'__'+k+'.npz')
