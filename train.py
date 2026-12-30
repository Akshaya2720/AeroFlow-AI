"""Synthetic daily rotations. All times in minutes from local midnight."""
import numpy as np
import pandas as pd
import joblib, json
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score, f1_score, average_precision_score, brier_score_loss
from sklearn.inspection import permutation_importance

ports = ['BOM','COK','BLR','DEL','HYD']
features = ['hour','rain','wind','traffic','inbound','turn','demand']
targets = ['departure','arrival','passengers']

def generate(days=100):
    rng = np.random.default_rng(2720)
    rows = []
    for day in range(days):
        for plane in range(40):
            port = ports[plane%5]
            start = 300 + int(rng.integers(180))
            previous = 0
            for leg in range(5):
                dest = rng.choice([p for p in ports if p != port])
                hour = start//60
                rain = round(rng.exponential(3),2)
                wind = int(rng.integers(5,45))
                traffic = rng.poisson(13 + 9*(hour in [7,8,17,18]))
                turn = int(rng.integers(35,65))
                demand = int(rng.integers(90,190))
                duration = int(rng.integers(75,135))
                dep = max(0,round(max(0,previous+35-turn)+1.6*rain+
                    max(0,wind-30)+1.4*max(0,traffic-16)+rng.normal(0,6)))
                arr = max(0,round(dep+rng.normal(-3,7)))
                rows.append([day,plane,leg,port,dest,start,start+dep,start+duration,
                    start+duration+arr,hour,rain,wind,traffic,previous,turn,demand,
                    dep,arr,rng.binomial(demand,.91)])
                previous,port,start = arr,dest,start+duration+turn
    return pd.DataFrame(rows,columns=['day','plane','leg','origin','destination',
        'scheduled','actual','due','landed']+features+targets)

def fit():
    df = generate()
    assert not df.isna().any().any() and not df.duplicated(['day','plane','leg']).any()
    df.to_csv('rotations.csv',index=False)
    tr,va,te = [df[df.day.between(a,b)] for a,b in [(0,69),(70,84),(85,99)]]
    models, report = {}, {'seed':2720,'rows':len(df),'source':'synthetic'}
    for target in targets:
        candidates = {'linear':LinearRegression(),'forest':RandomForestRegressor(
            n_estimators=20,max_depth=8,random_state=1),
            'boost':HistGradientBoostingRegressor(random_state=1,max_iter=60)}
        scores = {}
        for name,m in candidates.items():
            m.fit(tr[features],tr[target])
            scores[name] = mean_absolute_error(va[target],m.predict(va[features]))
        best = min(scores,key=scores.get)
        models[target] = m = candidates[best]
        y,p = te[target],m.predict(te[features])
        report[target] = dict(selected=best,validation_mae=scores,
            test_mae=mean_absolute_error(y,p),rmse=root_mean_squared_error(y,p),
            r2=r2_score(y,p),baseline_mae=float(abs(y-tr[target].median()).mean()))
    report['importance_mae'] = dict(zip(features,permutation_importance(
        models['departure'],te[features],te.departure,scoring='neg_mean_absolute_error',
        random_state=1,n_repeats=3).importances_mean))
    models['risk'] = LogisticRegression(max_iter=1000).fit(tr[features],tr.departure>=15)
    prob = models['risk'].predict_proba(te[features])[:,1]
    y = te.departure>=15
    report['risk'] = dict(f1=f1_score(y,prob>=.5),pr_auc_ap=average_precision_score(y,prob),
                          brier=brier_score_loss(y,prob))
    models['outlier'] = IsolationForest(random_state=1,contamination=.03).fit(tr[features])
    report['drift_std'] = ((te[features].mean()-tr[features].mean())/tr[features].std()).to_dict()
    joblib.dump(models,'models.joblib',compress=3)
    with open('metrics.json','w') as f:
        json.dump(report,f,indent=2)

if __name__ == '__main__':
    fit()
