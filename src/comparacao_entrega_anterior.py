"""Compara, nas mesmas dobras, o modelo final (RF 500, max_features=0.3, limiar 0.35) com a versão anterior da
entrega (RF 100 + SMOTENC). Executar da raiz: python src/comparacao_entrega_anterior.py"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SkP
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTENC
RED=["src_bytes_kb","dst_bytes_kb","total_bytes","same_srv_pct","protocolo_cod","num_outbound_cmds","is_host_login"]
LEAK=['tipo_alerta_soc','score_ids_legado','tempo_resposta_analista_min']
RANGES={"count":(0,511),"srv_count":(0,511),"dst_host_count":(0,255),"dst_host_srv_count":(0,255)}
def prep_feats(d):
    d=d.drop(columns=[c for c in RED+LEAK+['id'] if c in d.columns]).copy()
    for c in ["protocol_type","service","flag"]: d[c]=d[c].astype(object).map(lambda v: v.strip().lower() if isinstance(v,str) else v)
    for c,(lo,hi) in RANGES.items(): d.loc[(d[c]<lo)|(d[c]>hi),c]=np.nan
    for c in [c for c in d.columns if c.endswith('_rate')]: d.loc[(d[c]<0)|(d[c]>1),c]=np.nan
    for c in ['duration','src_bytes','dst_bytes']: d.loc[d[c]<0,c]=np.nan
    return d
tr=pd.read_csv('data/treino.csv'); y=(tr['class']=='anomaly').astype(int); X=prep_feats(tr.drop(columns='class'))
g=pd.util.hash_pandas_object(X,index=False).to_numpy()
nun=pd.Series(y.values).groupby(g).transform('nunique').to_numpy(); first=~pd.Series(g).duplicated().to_numpy()
clean_eval=first&(nun==1)
cat=X.select_dtypes(exclude='number').columns.tolist(); num=X.select_dtypes(include='number').columns.tolist()
def ct(enc): return ColumnTransformer([("c",SkP([("i",SimpleImputer(strategy="most_frequent")),("e",enc)]),cat),("n",SkP([("i",SimpleImputer(strategy="median")),("s",StandardScaler())]),num)])
def mine(): return Pipeline([("p",ct(OneHotEncoder(handle_unknown="infrequent_if_exist",min_frequency=0.001,sparse_output=False))),("m",RandomForestClassifier(500,max_features=0.3,n_jobs=4,random_state=42))])
def theirs(): return Pipeline([("p",ct(OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1))),("b",SMOTENC(categorical_features=[0,1,2],random_state=42,k_neighbors=3)),("m",RandomForestClassifier(100,n_jobs=4,random_state=42))])
res=[]
for seed_cv,shuffle in [(None,False),(42,True)]:
  cv=StratifiedGroupKFold(3,shuffle=shuffle,random_state=seed_cv)
  for k,(t,v) in enumerate(cv.split(X,y,g)):
    s=pd.DataFrame({'g':g[t],'y':y.iloc[t].values},index=t); ok=s.groupby('g')['y'].transform('nunique').eq(1); sel=s.loc[ok].drop_duplicates('g').index.to_numpy()
    for name,f in [("mine",mine),("theirs",theirs)]:
        m=f().fit(X.iloc[sel],y.iloc[sel]); p=m.predict_proba(X.iloc[v])[:,1]
        ths=[0.5]+([0.35] if name=="mine" else [])
        for th in ths:
            pr=(p>=th).astype(int); ce=clean_eval[v]
            res.append(dict(cv=f"shuffle={shuffle}",dobra=k,modelo=f"{name}@{th}",f1_todas=f1_score(y.iloc[v],pr,average='macro'),f1_unicas_sem_conflito=f1_score(y.iloc[v][ce],pr[ce],average='macro')))
    print(k,shuffle,flush=True)
r=pd.DataFrame(res); print(r.groupby(['cv','modelo'])[['f1_todas','f1_unicas_sem_conflito']].agg(['mean','std']).round(4))
