"""Rebuild advanced benchmarks from the synthetic rotation ledger."""
import json, os, hashlib
from pathlib import Path
import torch
from torch import nn
import optuna, shap, networkx as nx
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error as mae, average_precision_score
from sklearn.ensemble import HistGradientBoostingRegressor
from train import features, pd, np, ports
import statsmodels.api as sm

torch.manual_seed(42)
torch.set_num_threads(2)
device='cuda' if torch.cuda.is_available() else 'cpu'
d=pd.read_csv('rotations.csv').sort_values(['day','plane','leg'])
train,val,test=[d[d.day.between(i,j)].copy() for i,j in [(0,69),(70,84),(85,99)]]
report={'source':'synthetic','sha256':hashlib.sha256(Path('rotations.csv').read_bytes()).hexdigest()}

def compare():
    def fit(params):
        return XGBRegressor(n_jobs=2,random_state=42,n_estimators=90,**params).fit(train[features],train.departure)
    def objective(t):
        p=dict(max_depth=t.suggest_int('max_depth',2,7),learning_rate=t.suggest_float('learning_rate',.03,.25))
        return mae(val.departure,fit(p).predict(val[features]))
    study=optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective,n_trials=12)
    m=fit(study.best_params)
    cat=CatBoostRegressor(iterations=100,verbose=False,thread_count=2,allow_writing_files=False).fit(train[features],train.departure)
    report['delay_mae']={k:mae(test.departure,v.predict(test[features])) for k,v in [('XGBoost',m),('CatBoost',cat)]}
    report['params']=study.best_params
    values=shap.TreeExplainer(m)(test[features].iloc[:500]).values
    report['mean_abs_shap']=dict(zip(features,abs(values).mean(0).astype(float)))
    for q in [.05,.95]:
        model=HistGradientBoostingRegressor(loss='quantile',quantile=q,random_state=42)
        test.loc[:,str(q)]=model.fit(train[features],train.departure).predict(test[features])
    report['interval_coverage']=float(test.departure.between(test['0.05'],test['0.95']).mean())
    m.save_model('departure.ubj')

class RotationNet(nn.Module):
    """Directed one-hop predecessor and self messages. No future edges."""
    def __init__(self,width,kind):
        super().__init__()
        self.kind=kind
        self.project=nn.Linear(width,24)
        self.att=nn.Linear(48,1)
        self.head=nn.Sequential(nn.Linear(48,24),nn.ReLU(),nn.Linear(24,1))
    def forward(self,x):
        h=self.project(x).relu()
        prev=torch.cat([torch.zeros_like(h[:,:1]),h[:,:-1]],1)
        if self.kind=='independent':
            prev=torch.zeros_like(h)
        if self.kind=='attention':
            messages=torch.stack([h,prev],2)
            logits=self.att(torch.cat([h.unsqueeze(2).expand_as(messages),messages],-1))
            prev=(messages*logits.softmax(2)).sum(2)
        return self.head(torch.cat([h,prev],-1)).squeeze(-1)

def rotations():
    cols=[c for c in features if c!='inbound']
    x=torch.tensor(((d[cols]-train[cols].mean())/train[cols].std()).values,dtype=torch.float32,device=device).reshape(-1,5,len(cols))
    y=torch.tensor((d.departure>=15).values,dtype=torch.float32,device=device).reshape(-1,5)
    report['rotation_average_precision']={}
    for kind in ['independent','GraphSAGE','attention']:
        net=RotationNet(len(cols),kind).to(device)
        opt=torch.optim.Adam(net.parameters(),lr=.015)
        for _ in range(65):
            opt.zero_grad()
            loss=nn.functional.binary_cross_entropy_with_logits(net(x[:2800]),y[:2800])
            loss.backward()
            opt.step()
        prob=net(x[3400:]).detach().sigmoid().cpu().numpy()
        report['rotation_average_precision'][kind]=average_precision_score(y[3400:].cpu().numpy().ravel(),prob.ravel())
        if kind=='attention':
            report['day99_risk']=prob[-40:].round(4).tolist()
    graph=nx.from_pandas_edgelist(d.groupby(['origin','destination']).size().reset_index(name='count'),'origin','destination','count',create_using=nx.DiGraph())
    report['pagerank']=nx.pagerank(graph,weight='count')

def passengers():
    results={}
    for port in ports:
        f=d[d.origin==port]
        slots=f.groupby(f.day*48+f.scheduled//30).passengers.sum().reindex(range(4800),fill_value=0).values.reshape(100,48)
        forecasts={}
        for size in [1,2,12,48,336]:
            # Each origin starts at 06:00, simulated local time.
            history=slots.ravel()
            origins=np.arange(70,94)*48+12
            truth=np.array([history[o:o+size].sum() for o in origins])
            naive=np.array([history[o-336:o-336+size].sum() for o in origins])
            avg=np.array([np.mean([history[o-j*336:o-j*336+size].sum() for j in range(1,9)]) for o in origins])
            future=100*48+12
            estimate=np.mean([history[future-j*336:future-j*336+size].sum() for j in range(1,9)])
            lo,hi=np.quantile(truth-avg,[.05,.95])
            forecasts[str(size*30)]=dict(prediction=round(estimate),low=max(0,round(estimate+lo)),high=round(estimate+hi),weekly_mae=mae(truth,naive),rolling_mae=mae(truth,avg))
        results[port]=forecasts
    report['passengers']=results

def effects():
    # Simulated rainfall is independently assigned per flight.
    x=d[features].copy()
    x['slack_excess']=(x.inbound+35-x.turn).clip(lower=0)
    x['busy']=(x.traffic-16).clip(lower=0)
    x['gust']=(x.wind-30).clip(lower=0)
    reg=sm.OLS(d.departure,sm.add_constant(x)).fit(cov_type='cluster',cov_kwds={'groups':d.day})
    report['rain_minutes_per_mm']=[reg.params.rain,*reg.conf_int().loc['rain']]
    report['daily_mae']={}
    from app import models
    for day,g in test.groupby('day'):
        report['daily_mae'][int(day)]=mae(g.departure,models['departure'].predict(g[features]))

if __name__=='__main__':
    compare()
    rotations()
    passengers()
    effects()
    Path('benchmark.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    if os.getenv('MLFLOW_TRACKING_URI'):
        import mlflow
        with mlflow.start_run():
            mlflow.log_params(report['params'])
            mlflow.log_metrics(report['delay_mae'])
            mlflow.log_artifact('benchmark.json')
