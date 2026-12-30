import time, json, hashlib
from pathlib import Path
import simpy, httpx
from fastapi import HTTPException
from ortools.sat.python import cp_model
from app import app, Scenario, Field, today, np, FileResponse, data, features, models

coords={'BOM':(19.09,72.87),'COK':(10.15,76.40),'BLR':(13.20,77.71),'DEL':(28.56,77.10),'HYD':(17.24,78.43)}
cache={}

class Plan(Scenario):
    staffing: float=Field(1,ge=.25,le=1)
    cancellation: float=Field(0,ge=0,le=.8)
    closed: int=Field(0,ge=0,le=20)

@app.get('/lab')
def lab():
    return FileResponse('lab.html')

@app.get('/api/research')
def research():
    report=json.loads(Path('benchmark.json').read_text())
    report["comparison"]=json.loads(Path("horizons.json").read_text())
    report['matches_data']=report['sha256']==hashlib.sha256(Path('rotations.csv').read_bytes()).hexdigest()
    return report

@app.get('/api/monitor')
def monitor():
    ref=data[data.day<70][features]
    shift=((today[features].mean()-ref.mean())/ref.std()).abs()
    err=float(abs(today.departure-models['departure'].predict(today[features])).mean())
    return dict(day=99,mae=err,shift=shift.to_dict(),alerts=shift[shift>.25].index.tolist(),performance_alert=err>6)

@app.post('/api/feed')
def feed(s:Scenario):
    lat,lon=coords[s.airport]
    answer={}
    for key,url,params in [
        ('Open-Meteo','https://api.open-meteo.com/v1/forecast',dict(latitude=lat,longitude=lon,current='temperature_2m,precipitation,wind_speed_10m,visibility')),
        ('OpenSky','https://opensky-network.org/api/states/all',dict(lamin=lat-.35,lamax=lat+.35,lomin=lon-.35,lomax=lon+.35))]:
        k=(key,s.airport)
        old=cache.get(k)
        if old and time.time()-old['retrieved']<300:
            answer[key]=dict(old,status='cached')
            continue
        try:
            response=httpx.get(url,params=params,timeout=4)
            response.raise_for_status()
            raw=response.json()
            if key=='OpenSky':
                item={'timestamp':raw['time'],'nearby_states':len(raw['states']) if raw['states'] is not None else None}
            else:
                item={'current':raw['current'],'units':raw['current_units']}
            answer[key]=cache[k]=dict(status='live',retrieved=time.time(),values=item)
        except (httpx.HTTPError,ImportError,ValueError,KeyError,TypeError):
            answer[key]=dict(old,status='stale') if old else dict(status='unavailable')
    return answer

@app.post('/api/schedule')
def schedule(s:Plan):
    rows=list(today[today.destination==s.airport].sort_values('landed').itertuples())
    m=cp_model.CpModel()
    resources={g:[] for g in range(1,s.gates+1) if g!=s.closed}
    choices=[]
    costs=[]
    for i,r in enumerate(rows):
        start=m.new_int_var(r.landed,r.landed+60,f's{i}')
        remote=m.new_bool_var(f'r{i}')
        use={0:remote}
        m.add(start==r.landed).only_enforce_if(remote)
        costs.extend([start-r.landed,90*remote])
        for g,intervals in resources.items():
            if r.plane%4==0 and g%2==0:
                continue
            active=m.new_bool_var(f'x{i}_{g}')
            use[g]=active
            intervals.append(m.new_optional_fixed_size_interval_var(start,r.turn,active,f'i{i}_{g}'))
            costs.append(2*(g-1)*active)
        m.add_exactly_one(list(use.values()))
        choices.append((r,start,use))
    for intervals in resources.values():
        m.add_no_overlap(intervals)
    m.minimize(sum(costs))
    solver=cp_model.CpSolver()
    solver.parameters.max_time_in_seconds=2
    solver.parameters.num_search_workers=2
    status=solver.solve(m)
    if status not in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        raise HTTPException(503,'No schedule found within two seconds')
    plan=[]
    for r,start,use in choices:
        g=next(g for g,x in use.items() if solver.value(x))
        t=solver.value(start)
        plan.append(dict(plane=r.plane,gate=g,start=t,end=t+r.turn,wait=t-r.landed))
    return dict(status=solver.status_name(status),cost=solver.objective_value,bound=solver.best_objective_bound,plan=plan)

def experiment(s):
    samples=[]
    for seed in range(40):
        rng=np.random.default_rng(seed)
        env=simpy.Environment()
        lanes=simpy.Resource(env,max(1,int(s.counters*s.staffing)))
        count=s.gates-int(0<s.closed<=s.gates)
        if not count:
            raise HTTPException(422,'At least one gate must remain open')
        gates=simpy.Resource(env,count)
        runway=simpy.Resource(env,1)
        delays,waits,queues=[],[],[]
        def flight(at,n,weather):
            yield env.timeout(at-90)
            entered=env.now
            queues.append(len(lanes.queue))
            with lanes.request() as req:
                yield req
                waits.append(env.now-entered)
                yield env.timeout(n/2.5)
            yield env.timeout(max(0,at-45-env.now))
            with gates.request() as req:
                yield req
                yield env.timeout(45+weather)
                with runway.request() as slot:
                    yield slot
                    delays.append(env.now-at)
                    yield env.timeout(60/s.runway)
        for r in today[today.origin==s.airport].itertuples():
            if rng.random()>=s.cancellation:
                env.process(flight(r.scheduled,rng.poisson(.91*r.demand*s.demand),rng.exponential(3+s.rain)))
        env.run()
        if delays:
            samples.append([np.mean(delays),np.mean(waits),max(queues),len(delays)])
    if not samples:
        raise HTTPException(422,'No active flights')
    return np.array(samples)

@app.post('/api/twin')
def twin(s:Plan):
    x=experiment(s)
    result={'mean_delay':float(x[:,0].mean()),'queue_wait':float(x[:,1].mean()),'peak_groups':float(x[:,2].mean()),'operated':float(x[:,3].mean()),'delay_p90':float(np.quantile(x[:,0],.9))}
    options={}
    for field,cap in [('counters',40),('gates',20),('runway',60)]:
        if getattr(s,field)<cap:
            y=experiment(s.model_copy(update={field:getattr(s,field)+1}))
            delta=x[:,0]-y[:,0]
            options[field]=[float(delta.mean()),*np.quantile(delta,[.05,.95]).tolist()]
    return dict(result=result,minutes_saved_per_extra_unit=options)
