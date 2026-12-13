"""Descriptive Mac-only audit. Resample traffic seeds, conditioning on the fitted policies."""
from pathlib import Path
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parents[1] / 'output/mac_audit'
d = pd.concat([pd.read_csv(base / f'{n}_3000.csv') for n in ('corridor','variants')], ignore_index=True)
keys = ['method','train','seed']
assert not d.duplicated(keys).any() and len(d) == 2500
for (_, _), group in d.groupby(['method','train']):
    assert sorted(group.seed) == list(range(3000,3100))
same = d[d.method.isin(['ours','fixed_gate','no_gate','proxy_gate','mask_only'])]
assert (same.groupby('train').sha256.nunique() == 1).all()
fields = ['collision','arrived','timeout','drac','pet','jerk']
d[['collision','arrived','timeout','pet']] *= 100
byseed = d.groupby(['method','train'])[fields].mean()
byseed.to_csv(base/'mac_per_model.csv',float_format='%.6f')
print(d.groupby('method')[fields].mean().round(4).to_string())
print(d.groupby('method')[['motor','gridlock','drain']].sum())
print(d.loc[((d.collision>0) & (d.method!='wo_shield')) | (d.drain>0),keys+['collision','drain']])
rng = np.random.default_rng(20261213)
idx = rng.integers(100,size=(10000,100))
m = d.groupby(['method','seed'])[fields].mean()
rows = []
for name in d.method.unique():
    if name == 'ours':
        continue
    for field in fields:
        if field == "collision":  # Sparse counts are reported directly.
            continue
        x = (m.loc['ours',field] - m.loc[name,field]).to_numpy()
        lo,hi = np.percentile(x[idx].mean(axis=1),[2.5,97.5])
        rows.append((name,field,x.mean(),lo,hi))
delta = pd.DataFrame(rows,columns=['comparator','metric','full_minus_comparator','lo','hi'])
delta.to_csv(base/'mac_paired.csv', index=False,float_format='%.6f')
print(delta[delta.metric.isin(['drac','timeout','arrived','jerk'])].round(4).to_string(index=False))
u=d[d.method=='ours'].groupby('seed').sum(numeric_only=True)
def rate(a,b):
    v=u[a].to_numpy()
    z=u[b].to_numpy()
    return v.sum()/z.sum(),v[idx].sum(1)/z[idx].sum(1)
def ci(pair):
    return [round(float(100*x),3) for x in (pair[0],*np.percentile(pair[1],[2.5,97.5]))]
for field in ('blocked','changed','kept_but_changed','yield_unavailable','gate_off','defaults','brake_switch'):
    print(field, int(u[field].sum()),'of',int(u.active.sum()),ci(rate(field,'active')))
print('missed share of changed',ci(rate('kept_but_changed','changed')))
a,b=rate('hidden_switch','hidden'),rate('other_switch','other')
print('hidden',ci(a),'other',ci(b),'difference',ci((a[0]-b[0],a[1]-b[1])))
print('ratio',a[0]/b[0],np.percentile(a[1]/b[1],[2.5,97.5]))
