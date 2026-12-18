"""Read-only adapters for the completed RESS ABCD study and frozen fits."""
from pathlib import Path
import os,sys,hashlib,json,datetime,csv,io,time,zipfile
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
OUT=BASE/'work/sensitivity'
def need(b,msg):
    if not b:raise RuntimeError(msg)
def digest(p):
    need(p.is_file(),'Missing: '+str(p))
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(p,h):need(digest(p)==h,'Unexpected file identity: '+str(p))
def read(p):return json.loads(p.read_bytes())
P={'excess': [-0.001987995316311532, -0.0008929849254773624, 0.006365146902525109, 0.019267802914391407, 0.02469748363121232, 0.6957804729269319], 'reference_n': 4020}
import run_ress as u
import numpy as np
write,save,load=u.write,u.save,u.load
K=u.MAIN
Ls=(90,30,45,60,75)
JOBS=[(L,k) for L in Ls for k in K]
GROUPS={'s13':[0],'s43':[1],'s44':[2],'all':[0,1,2],'omit44':[0,1],'omit13':[1,2],'omit43':[0,2]}
def task(L,k):return 'L%d_%s'%(L,k)
def result(L,k):return OUT/'runs'/(task(L,k)+'.npz')
def data(g,*cols):
    with np.load(u.datafile(g),allow_pickle=False) as z:return {k:z[k] for k in cols}
def legacy(g,k):
    with np.load(u.result(g,k),allow_pickle=False) as z:return z['risk']
def ratio(x,y):return float(x)/float(y) if y else None
def date(t):return (datetime.date(2025,10,1)+datetime.timedelta(days=int(t))).isoformat()
def byseed(values):
    # Rows are fits. Average contributions within each model, then pair by seed.
    for group,j in GROUPS.items():
        a=values[j].mean(0);b=values[np.array(j)+3].mean(0)
        yield group,a,b,a-b
def counts(x):return int(np.sum(x))
def arr(x):return np.asarray(x,dtype=float)
def manifest():return read(u.ROOT/'manifest.json')
def state(stage,**kw):
    print(stage,kw,flush=True)
    write(OUT/'state.json',dict(stage=stage,updated=datetime.datetime.now().isoformat(),**kw))
def stamp():return digest(BASE/'SHA256.txt')
def done(L,k,deep=True):
    p=result(L,k);r=p.with_suffix('.json')
    if not r.exists():return False
    m=read(r)
    need(m['job']==task(L,k) and m['version']==stamp(),'Mismatched run '+str(r))
    if deep:verify(p,m['sha256'])
    return True
