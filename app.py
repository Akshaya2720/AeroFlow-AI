import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import json, joblib
from pathlib import Path
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from scipy.optimize import linear_sum_assignment
from train import pd,np,ports,features,targets

app = FastAPI(title='AeroFlow AI | Synthetic operations')
data = pd.read_csv('rotations.csv')
today = data[data.day==99].copy()
models = joblib.load('models.joblib')
metrics = json.loads(Path('metrics.json').read_text())
today['alert'] = models['outlier'].predict(today[features])<0

class Scenario(BaseModel):
    airport: str = Field('BOM',pattern='^('+'|'.join(ports)+')$')
    gates: int = Field(4,ge=1,le=20)
    counters: int = Field(6,ge=1,le=40)
    rain: float = Field(0,ge=0,le=50)
    demand: float = Field(1,ge=.5,le=2)
    runway: int = Field(12,ge=1,le=60)

@app.get('/')
def home():
    return FileResponse('index.html')

@app.get('/health')
@app.get('/ready')
def health():
    return {'rows':len(data),'synthetic':True,'models':list(models)}

@app.get('/api/airports')
def airports():
    return ports

@app.get('/api/flights')
def flights(offset:int=Query(0,ge=0),limit:int=Query(50,ge=1,le=200)):
    return today.iloc[offset:offset+limit].to_dict('records')

@app.get('/api/anomalies')
def anomalies():
    return today[today.alert].to_dict('records')

@app.get('/api/weather')
def weather():
    return today.groupby('origin')[['rain','wind']].mean().to_dict('index')

@app.get('/api/analytics/overview')
def overview():
    return today.groupby('origin').agg({'departure':'mean','arrival':'mean',
        'passengers':'sum','alert':'sum'}).to_dict('index')

@app.get('/api/models/metrics')
def results():
    return metrics

@app.get('/api/data/quality')
def quality():
    return dict(missing=int(data.isna().sum().sum()),duplicates=int(data.duplicated(
        ['day','plane','leg']).sum()),rows=len(data))

@app.post('/api/predict/delay')
@app.post('/api/predict/congestion')
def forecast(s:Scenario):
    f = today[today.origin==s.airport].copy()
    f.rain += s.rain
    f['demand'] = f.demand*s.demand
    for t in targets:
        f[t] = models[t].predict(f[features]).clip(0).round(1)
    f['risk'] = models['risk'].predict_proba(f[features])[:,1].round(3)
    hourly = f.groupby('hour').passengers.sum()
    return dict(hourly=hourly.to_dict(),flights=f[['plane','leg','destination',
        'scheduled','risk']+targets].sort_values('scheduled').to_dict('records'))

@app.post('/api/predict/propagation')
def propagate(s:Scenario):
    # Topological traversal of the rotation chains
    extra, impact = {}, dict.fromkeys(ports,0.)
    for r in today.itertuples():
        delay = max(0,extra.get(r.plane,0)+35-r.turn)
        if r.origin==s.airport:
            delay += 1.6*s.rain
        impact[r.destination] += delay
        extra[r.plane] = delay
    return impact

@app.post('/api/optimize/gates')
def gates(s:Scenario):
    f = today[today.destination==s.airport].sort_values('landed')
    # Match each half-hour arrival bank to compatible gates or remote stands.
    def allocate(opt):
        free = np.zeros(s.gates)
        plan = []
        for _,bank in f.groupby(f.landed//30):
            n = len(bank)
            cost = np.full((n,s.gates+n),90.)
            for i,r in enumerate(bank.itertuples()):
                for j in range(s.gates):
                    wait = max(0,free[j]-r.landed)
                    cost[i,j] = 1e6 if r.plane%4==0 and j%2 else wait+2*j
            if opt:
                ids = linear_sum_assignment(cost)[1]
            else:
                ids = []
                for row in cost:
                    ids.append(min((j for j in range(len(row)) if j not in ids),key=row.take))
            for i,(r,j) in enumerate(zip(bank.itertuples(),ids)):
                gate = int(j)+1 if j<s.gates else None
                start = int(max(free[j],r.landed)) if gate else r.landed
                if gate:
                    free[j] = start+45
                plan.append(dict(plane=r.plane,gate=gate,start=start,end=start+45,cost=float(cost[i,j])))
        return dict(cost=sum(p['cost'] for p in plan),plan=plan)
    return dict(fcfs=allocate(False),optimized=allocate(True))

def trial(s):
    rng = np.random.default_rng(42)
    f = today[today.origin==s.airport].sort_values('scheduled')
    waits, delays = [], []
    for _ in range(80):
        security = runway = 0
        available = np.zeros(s.gates)
        for r in f.itertuples():
            count = rng.poisson(r.demand*s.demand*.91)
            start = max(security,r.scheduled-90)
            service = count/(s.counters*1.4)
            waits.append(start-r.scheduled+90+service/2)
            security = start+service
            j = available.argmin()
            ready = max(available[j],r.scheduled-45,security)+45
            off = max(ready+rng.exponential(3+s.rain),runway)
            available[j] = off
            runway = off+60/s.runway
            delays.append(off-r.scheduled)
    return dict(wait=float(np.mean(waits)),delay=float(np.mean(delays)),
                p95=float(np.percentile(delays,95)))

@app.post('/api/simulate')
@app.post('/api/scenarios')
def scenario(s:Scenario):
    result = trial(s)
    options = {}
    for key in ['gates','counters','runway']:
        if getattr(s,key)<{'gates':20,'counters':40,'runway':60}[key]:
            alt = trial(s.model_copy(update={key:getattr(s,key)+1}))
            options[key] = result['delay']+result['wait']-alt['delay']-alt['wait']
    best = max(options,key=options.get) if options else None
    return dict(baseline=trial(Scenario(airport=s.airport)),scenario=result,
        savings=options,action=f'Increase {best} by one' if best and options[best]>.01
        else 'No measurable gain from one extra unit')

# Register the optional research console after the baseline routes.
if os.path.exists('operations.py') and os.getenv('AERO_BASE_ONLY') != '1':
    import operations
