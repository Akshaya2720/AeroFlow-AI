"""Direct multi-horizon regression. Each input is available at 06:00."""
import torch
from torch import nn
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
import json
from pathlib import Path
from train import ports
torch.set_num_threads(2)
torch.manual_seed(42)
d=pd.read_csv('rotations.csv')
sizes=[1,2,12,48,336]
def evaluate(port):
    f=d[d.origin==port]
    counts=f.groupby(f.day*48+f.scheduled//30).passengers.sum().reindex(range(4800),fill_value=0).to_numpy()
    origins=np.arange(7,94)*48+12
    past=np.array([counts[o-336:o].reshape(7,48) for o in origins])/200
    y=np.array([[counts[o:o+s].sum() for s in sizes] for o in origins])
    split=56 # last training target ends at day 69 06:00
    scale=y[:split].std(0).clip(1)
    mean=y[:split].mean(0)
    x=torch.tensor(past,dtype=torch.float32)
    target=torch.tensor((y-mean)/scale,dtype=torch.float32)
    lstm=nn.LSTM(48,16,batch_first=True)
    head=nn.Linear(16,5)
    opt=torch.optim.Adam([*lstm.parameters(),*head.parameters()],lr=.01)
    for _ in range(30):
        opt.zero_grad()
        loss=nn.functional.mse_loss(head(lstm(x[:split])[0][:,-1]),target[:split])
        loss.backward()
        opt.step()
    preds=head(lstm(x[63:])[0][:,-1]).detach().numpy()*scale+mean
    output={}
    for j,s in enumerate(sizes):
        actual=y[63:,j]
        boost=XGBRegressor(n_estimators=35,max_depth=2,n_jobs=2).fit(past[:split].reshape(split,-1),y[:split,j])
        xb=boost.predict(past[63:].reshape(len(actual),-1))
        series=(y[:,j]-mean[j])/scale[j]
        fit=SARIMAX(series[:split],order=(1,0,0),seasonal_order=(1,0,0,7)).fit(disp=False)
        sar=[]
        for i in range(63,len(y)):
            known=i-int(np.ceil(s/48))+1
            # Filter only completed windows at each forecast origin.
            state=fit.apply(series[:known],refit=False)
            sar.append(state.forecast(i-known+1)[-1]*scale[j]+mean[j])
        output[str(s*30)]={name:float(np.mean(abs(actual-np.maximum(0,est)))) for name,est in [('LSTM',preds[:,j]),('XGBoost',xb),('SARIMA',sar)]}
    return output
if __name__=='__main__':
    Path('horizons.json').write_text(json.dumps({p:evaluate(p) for p in ports},indent=2))
