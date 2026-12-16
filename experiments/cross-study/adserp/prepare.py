"""Join AdSERP gaze, final clicks, AllSERP v1.1.1 AOIs. No participant-level outputs in the report."""
from pathlib import Path
import csv, io, json, zipfile, hashlib, sys, collections
import numpy as np
import pandas as pd

OUT = Path(__file__).parent

def files(z):
    return {Path(k).stem:k for k in z.namelist() if not k.startswith('__MACOSX') and k.endswith(('.xml','.csv'))}

def read(z, k):
    return csv.DictReader(io.TextIOWrapper(z.open(k),encoding="utf-8-sig"))

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def events(root, aux):
    geometry = json.loads((aux/'geometry.json').read_text())['trials']
    errors=0
    values={}
    distances=[]
    with zipfile.ZipFile(root/'mouse-movement-data.zip') as mouse, zipfile.ZipFile(root/'fixation-data.zip') as gaze, zipfile.ZipFile(aux/'trial-metadata.zip') as xml:
        m,g,h=map(files,[mouse,gaze,xml])
        for tid,geo in geometry.items():
            errors+=int(geo['metadata_sha256'] != hashlib.sha256(xml.read(h[tid])).hexdigest())
            clicks=[(int(r['timestamp']),float(r['xpos']),float(r['ypos'])) for r in read(mouse,m[tid]) if r['event']=='click']
            fix=np.array([(int(r['timestamp']),float(r['FPOGX']),float(r['FPOGY']),float(r['FPOGD'])) for r in read(gaze,g[tid])],float).reshape(-1,4)
            sx=geo['screenshot_width']/geo['document_width']
            sy=geo['screenshot_height']/geo['document_height']
            if clicks:
                t,x,y=clicks[-1]
                x*=sx
                y*=sy
                lead=fix[:,0]+fix[:,3]*.5-t
                sel=(lead>=-1500)&(lead<=0)
                if sel.any():
                    distances.append(np.hypot(fix[sel,1]-x,fix[sel,2]-y).min())
            else:
                x=y=t=np.nan
            values[tid]=(t,x,y,fix,len(clicks))
    audit=dict(xml_hash_mismatches=errors, total=len(values),lead_trials=len(distances),
               lead_median_px=float(np.median(distances)),lead_far_250=int(np.sum(np.array(distances)>250)))
    return values,audit

def prepare(frame, observations):
    frame=frame.sort_values(['trial_id','rank']).reset_index(drop=True)
    records=[]
    audit=collections.Counter()
    for tid,part in frame.groupby('trial_id',sort=False):
        t,x,y,f,nclick=observations[tid]
        bounds=part[['left_x','top_y','right_x','bottom_y']].values
        def inside(x,y):
            return ((x>=bounds[:,0]) & (x<=bounds[:,2]) & (y>=bounds[:,1]) & (y<=bounds[:,3]))
        at=inside(x,y)
        n=int(at.sum())
        audit['trials']+=1
        audit['no_click']+=int(not nclick)
        audit['outside']+=int(n==0 and nclick>0)
        audit['multi_match']+=int(n>1)
        audit['single_match']+=int(n==1)
        audit['matched_with_gaze']+=int(n==1 and len(f)>0)
        audit['multiple_clicks']+=int(nclick>1)
        if n>1:at[:]=False
        dur=np.minimum(f[:,3],np.maximum(0,t-f[:,0]))
        z=inside(f[:,1,None],f[:,2,None]) & (dur[:,None]>0)
        z[z.sum(axis=1)>1]=False
        dwell=z.T @ np.nan_to_num(dur)
        early=z.T @ np.nan_to_num(np.minimum(f[:,3],np.maximum(0,t-500-f[:,0])))
        full=z.T @ (f[:,3]*(f[:,0]+f[:,3]<=t))
        seen=z.any(axis=0)
        above=np.where(n==1,int(np.argmax(at))-np.arange(len(at)),np.nan)
        first=np.min(np.where(z, f[:,0,None], np.inf),axis=0,initial=np.inf)
        order=np.argsort(np.argsort(first,kind='stable'),kind='stable')
        first_clicked = float((at & seen).any() and not (first<first[np.argmax(at)]).any())
        for j in range(len(part)):
            records.append((int(at[j]),above[j],int(seen[j]),dwell[j],early[j],full[j],len(f),nclick,order[j] if seen[j] else -1,first_clicked))
    more=pd.DataFrame(records,columns=['click','to_click','look','dwell','early','full','nfix','nclick','fix_order','winner_first'])
    frame=frame[['trial_id','uid','rank','etype','top_y','bottom_y','left_x','right_x','screen_height','batch','trial']].join(more)
    frame['pos']=frame['rank']+1
    frame['height']=frame.bottom_y-frame.top_y
    frame['width']=frame.right_x-frame.left_x
    frame['visible0']=frame.bottom_y.le(frame.screen_height).astype(int)
    audit['n_rows']=len(frame)
    audit['n_users']=frame.uid.nunique()
    return frame,dict(audit)

def main(root,aux):
    src={'gap':root/'adserp_aois_by_trial_id_typed_gapfill.csv','tight':aux/'tight.csv','hybrid':aux/'hybrid.csv'}
    events_by_id, audit = events(root,aux)
    for k,path in src.items():
        frame,info=prepare(pd.read_csv(path),events_by_id)
        frame.to_parquet(aux/(k+'.parquet'),index=False)
        audit[k]=info
        print(k,info,flush=True)
    audit['checksums']={p.name:digest(p) for p in [*src.values(),root/'fixation-data.zip',root/'mouse-movement-data.zip',aux/'geometry.json',aux/'trial-metadata.zip']}
    print(audit['lead_trials'],audit['lead_median_px'],audit['lead_far_250'],audit['xml_hash_mismatches'])
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2,default=int))

if __name__=='__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
