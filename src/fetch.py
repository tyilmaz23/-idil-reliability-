from run_ress import *
import math
WORK=W/'days'
CHANNELS=[]
ensure=require
atom=write

def number(s):
    if not s or not s.strip():return math.nan
    try: v=float(s)
    except (ValueError,OverflowError):return math.nan
    return v if math.isfinite(v) else math.nan
def cachefile(day):return WORK/(day+'.npz')
def cached(day,FINGERPRINT):
    p=cachefile(day)
    try:
        stamp=read(p.with_suffix('.json'))
        return stamp['program']==FINGERPRINT and stamp['hash']==sha(p)
    except (OSError,ValueError,KeyError):return False

def extract_day(job):
    day,name,member,models,features,FINGERPRINT=job
    serial=[];families=[];events=[];values=[]
    missing_cols=[];invalid=0;scanned=0
    with zipfile.ZipFile(RAW/name) as z,z.open(member) as f:
        reader=csv.reader(io.TextIOWrapper(f,encoding='utf-8-sig',newline=''),strict=True)
        head=[s.strip().lower() for s in next(reader)]
        def pos(key):
            ensure(head.count(key)<=1,'Ambiguous column '+key+' '+day)
            return head.index(key) if key in head else -1
        mid,sid,di,ei=[pos(k) for k in ('model','serial_number','date','failure')]
        ensure(min(mid,sid,di,ei)>=0,'Missing keys '+day)
        cols=[pos(k) for k in features+CHANNELS]
        missing_cols=[k for k,i in zip(features+CHANNELS,cols) if i<0]
        for row in reader:
            if not row:continue
            scanned+=1
            ensure(len(row)>mid,'Malformed CSV record '+day)
            if row[mid] not in models:continue
            ensure(len(row)==len(head) and row[di]==day,'Malformed selected row '+day)
            if not row[sid].strip():continue
            ev=number(row[ei])
            ensure(ev in (0,1),'Bad failure flag '+day)
            serial.append(row[sid]);families.append(models[row[mid]]);events.append(int(ev))
            vs=[number(row[c]) if c>=0 else math.nan for c in cols]
            if cols[1]>=0 and row[cols[1]].strip() and math.isnan(vs[1]):invalid+=1
            values.append(vs)
    require(serial and features[1] not in missing_cols and len(set(serial))==len(serial),'Missing data or duplicate drive '+day)
    require(set(families)==set(models.values()),'Missing selected model on '+day)
    target=cachefile(day)
    tmp=target.with_suffix('.part')
    with tmp.open('wb') as out:
        np.savez(out,serial=np.asarray(serial,dtype=str),family=np.asarray(families,np.int16),
                 events=np.asarray(events,np.int8),values=np.asarray(values,dtype='f8').reshape(-1,len(cols)),
                 scanned=scanned,invalid=invalid,missing_cols=','.join(missing_cols))
    tmp.replace(target)
    atom(target.with_suffix('.json'),dict(program=FINGERPRINT,hash=sha(target)))
    return day


def collect():
    WORK.mkdir(exist_ok=True,parents=True)
    manifest=read(ROOT/'manifest.json')
    files={}
    archives={}
    for p in sorted(RAW.glob('*.zip')):
        archives[p.name]=sha(p)
        with zipfile.ZipFile(p) as z:
            for info in z.infolist():
                name=Path(info.filename).name
                if '__MACOSX' in info.filename or name[-4:].lower()!='.csv' or name[:-4] not in days():continue
                day=name[:-4]
                key=(info.CRC,info.file_size)
                if day in files:require(files[day][2]==key,'Conflicting copies of '+day)
                files[day]=(p.name,info.filename,key)
    missing=sorted(set(days())-set(files))
    require(not missing,'Place the four Drive Stats ZIPs in data/. Missing dates: '+str(missing[:10]))
    provenance=dict(archives=archives,version=sha(BASE/'SHA256.txt'))
    lock=W/'inputs.json'
    if lock.exists():require(read(lock)==provenance,'Inputs changed. Move work/ aside first.')
    write(lock,provenance)
    token=sha(lock)
    for i,d in enumerate(days(),1):
        p,name,_=files[d]
        if not cached(d,token):
            extract_day((d,p,name,manifest['group_ids'],manifest['feature_names'],token))
        if i%10==0 or i==365:print('Days',i,'/ 365',flush=True)
