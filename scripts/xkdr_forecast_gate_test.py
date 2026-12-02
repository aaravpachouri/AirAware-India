"""Pre-fixed forecast gate test on 12 months of XKDR CPCB station-hour AQI.
Config fixed before any test-set look. Mirrors repo gate (monthly_station_forecast.train_monthly_models)."""
import json, sys, math, numpy as np, pandas as pd, duckdb
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
import os
D=os.environ.get("XKDR_DATA_DIR","data/")
H=int(sys.argv[1]) if len(sys.argv)>1 else 2
CFG=dict(horizon_days=H, model="HistGradientBoostingRegressor(loss=absolute_error,max_depth=2,max_iter=300,learning_rate=0.05,min_samples_leaf=100,random_state=42)",
         target="aqi(t+H) - aqi(t)", shrink=0.5, bar=0.05, anchors_utc_hours=[0,6,12,18], split_q=0.8, purge_days=H+1, grid_deg=2)
c=duckdb.connect()
df=c.execute(f"select station_id, epoch(hour_utc) as ts, reconstructed_cpcb_aqi a, subindex_pm25 s1, subindex_pm10 s2, subindex_no2 s3, subindex_so2 s4, subindex_co s5, subindex_o3 s6, subindex_nh3 s7 from '{D}xkdr_cpcb_derived/xkdr_cpcb_station_hour_aqi.parquet' where aqi_eligible and reconstructed_cpcb_aqi is not null").df()
reg={r['station_id']:r for r in json.load(open(D+'xkdr_cpcb/cpcb_station_registry.json'))['data']}
t0=int(df.ts.min()//3600*3600); df['h']=((df.ts-t0)//3600).astype(int); T=int(df.h.max())+1
sids=sorted(df.station_id.unique(), key=lambda s:int(s.split('_')[1])); idx={s:i for i,s in enumerate(sids)}
df['i']=df.station_id.map(idx); S=len(sids)
M={}
for col in ['a','s1','s2','s3','s4','s5','s6','s7']:
    m=np.full((S,T),np.nan,np.float32); m[df.i.values,df.h.values]=df[col].values.astype(np.float32); M[col]=m
A=M['a']
lat=np.array([reg.get(s,{}).get('latitude',np.nan) for s in sids],float); lon=np.array([reg.get(s,{}).get('longitude',np.nan) for s in sids],float)
cell=np.where(np.isfinite(lat),(np.floor(lat/2)*1000+np.floor(lon/2)).astype(float),-1)
cellid=pd.factorize(cell)[0]
def regional(t):  # mean AQI by 2-degree cell at hour t
    v=A[:,t]; out=np.full(S,np.nan)
    ok=np.isfinite(v)
    s=np.bincount(cellid[ok],v[ok],minlength=cellid.max()+1); n=np.bincount(cellid[ok],minlength=cellid.max()+1)
    r=np.where(n>0,s/np.maximum(n,1),np.nan); return r[cellid]
import os
WORK=os.environ.get('XKDR_WORK_DIR','/tmp')
CACHE=f'{WORK}/frame_h{H}.parquet'
rows=[]
first_dt=pd.Timestamp(t0,unit='s',tz='UTC')
for t in (range(48,T-24*H) if not os.path.exists(CACHE) else []):
    ts=first_dt+pd.Timedelta(hours=t)
    if ts.hour not in (0,6,12,18): continue
    a0,a1,a2=A[:,t],A[:,t-24],A[:,t-48]; y=A[:,t+24*H]
    ok=np.isfinite(a0)&np.isfinite(a1)&np.isfinite(a2)&np.isfinite(y)
    if not ok.any(): continue
    reg0,reg1=regional(t),regional(t-24); nat0=np.nanmean(a0); nat1=np.nanmean(a1)
    f=pd.DataFrame({'station':np.arange(S),'issued':ts,'aqi':a0,'lag24':a1,'lag48':a2,'mean3':(a0+a1+a2)/3,
        'd1':a0-a1,'d2':a1-a2,'hs':math.sin(2*math.pi*ts.hour/24),'hc':math.cos(2*math.pi*ts.hour/24),
        'ws':math.sin(2*math.pi*ts.weekday()/7),'wc':math.cos(2*math.pi*ts.weekday()/7),
        'doy_s':math.sin(2*math.pi*ts.dayofyear/365),'doy_c':math.cos(2*math.pi*ts.dayofyear/365),
        'reg':reg0,'reg_tr':reg0-reg1,'nat':nat0,'nat_tr':nat0-nat1,'dev':a0-reg0,'lat':lat,'lon':lon,'y':y})
    for k in ['s1','s2','s3','s4','s5','s6','s7']:
        f[k]=M[k][:,t]; f[k+'_d']=M[k][:,t]-M[k][:,t-24]
    rows.append(f[ok])
if os.path.exists(CACHE): fr=pd.read_parquet(CACHE)
else:
    fr=pd.concat(rows,ignore_index=True); fr['sid']=[int(sids[i].split('_')[1]) for i in fr.station]
    for c_ in fr.columns:
        if fr[c_].dtype==np.float64: fr[c_]=fr[c_].astype(np.float32)
    fr.to_parquet(CACHE); 
    if len(sys.argv)>2 and sys.argv[2]=='build': print('built',len(fr)); sys.exit(0)
FEATS=[c_ for c_ in fr.columns if c_ not in ('station','issued','y','sid')]
span=(fr.groupby('sid').issued.agg(lambda x:(x.max()-x.min()).days))
fr=fr[fr.sid.isin(span[span>=H+3].index)].copy()
split=fr.issued.quantile(.8); cut=split-pd.Timedelta(days=H+1)
ids=sorted(fr.sid.unique()); held=set(ids[-int(math.ceil(len(ids)*.2)):])
def sample(d):
    hh=(d.sid%4)*6; return d[d.issued.dt.hour==hh]
def fit_pred(train,test):
    m=HistGradientBoostingRegressor(loss='absolute_error',max_depth=2,max_iter=300,learning_rate=0.05,min_samples_leaf=100,random_state=42)
    m.fit(train[FEATS],train.y-train.aqi)
    return test.aqi.values+CFG['shrink']*m.predict(test[FEATS])
def metrics(te,p):
    y=te.y.values; mp=mean_absolute_error(y,te.aqi); m3=mean_absolute_error(y,te.mean3); mm=mean_absolute_error(y,p); b=min(mp,m3)
    return dict(samples=len(te),stations=int(te.sid.nunique()),model_mae=round(mm,3),persistence_mae=round(mp,3),mean3_mae=round(m3,3),best_baseline=round(b,3),improvement_pct=round((b-mm)/b*100,3))
res=dict(config=CFG,features=FEATS,stations_total=len(ids),rows=len(fr),split=str(split))
ttr=fr[fr.issued<cut]; tte=sample(fr[fr.issued>=split])
mt=metrics(tte,fit_pred(ttr,tte)); 
st=fr[(~fr.sid.isin(held))&(fr.issued<cut)]; ste=sample(fr[fr.sid.isin(held)&(fr.issued>=split)])
ms=metrics(ste,fit_pred(st,ste))
res['temporal']=mt; res['station_holdout']=ms
res['temporal_pass']=mt['improvement_pct']>=5; res['station_pass']=ms['improvement_pct']>=5; res['PASS']=res['temporal_pass'] and res['station_pass']
res['train_rows_temporal']=len(ttr); res['test_window']=[str(tte.issued.min()),str(tte.issued.max())]
print(json.dumps(res,indent=1)); json.dump(res,open(f'{WORK}/result_h{H}.json','w'),indent=1)
