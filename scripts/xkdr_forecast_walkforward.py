import os,pandas as pd,numpy as np,math,json
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error as mae
H=2; fr=pd.read_parquet(os.environ.get('XKDR_WORK_DIR','/tmp')+'/frame_h2.parquet')
F=[c for c in fr.columns if c not in('station','issued','y','sid')]
out=[]
for m0 in pd.date_range('2025-12-01','2026-09-01',freq='MS',tz='UTC'):
    m1=m0+pd.offsets.MonthBegin(1); tr=fr[fr.issued<m0-pd.Timedelta(days=H+1)]; te=fr[(fr.issued>=m0)&(fr.issued<m1)]
    te=te[te.issued.dt.hour==(te.sid%4)*6]
    if len(tr)<20000 or len(te)<500: continue
    mdl=HistGradientBoostingRegressor(loss='absolute_error',max_depth=2,max_iter=300,learning_rate=0.05,min_samples_leaf=100,random_state=42).fit(tr[F],tr.y-tr.aqi)
    p=te.aqi.values+.5*mdl.predict(te[F]); b=min(mae(te.y,te.aqi),mae(te.y,te.mean3))
    out.append((str(m0.date()),len(tr),len(te),round(b,2),round(mae(te.y,p),2),round((b-mae(te.y,p))/b*100,2)))
for o in out: print(o)
