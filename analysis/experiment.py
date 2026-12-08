"""Fit the rule weights and evaluate fresh SPURS predictions. Standard library only."""
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter
from analysis.model import FEATURES, make_candidates, ridge_candidates, top20, measure, diagnostic

DATA=None
OUT=None
BASE='spurs'
ADJUSTED='spurs_adjusted'
SENS='spurs_adjusted_sensitivity'

def read_gz_map(name,value):
    grouped=defaultdict(dict)
    with gzip.open(DATA/name,'rt',newline='') as f:
        for row in csv.DictReader(f):
            n,e=row['parent'],row['edit'];v=float(row[value])
            if not isfinite(v) or e in grouped[n]:raise ValueError(f'Invalid or duplicate {e} on {n}')
            grouped[n][e]=v
    return grouped

def dump_csv(file,rows):
    with (OUT/file).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def quantile(v,q):
    pos=q*(len(v)-1);i=int(pos)
    return v[i]+(pos-i)*(v[min(i+1,len(v)-1)]-v[i])

def bootstrap(deltas,indices):
    n=len(deltas)
    if len(indices)!=10000*n or max(indices)>=n:raise ValueError('Invalid paired bootstrap design')
    samples=sorted(sum(deltas[i] for i in indices[j:j+n])/n for j in range(0,len(indices),n))
    return mean(deltas),quantile(samples,.025),quantile(samples,.975)

def main(data, out):
    global DATA, OUT
    DATA, OUT = data, out
    start=perf_counter()
    OUT.mkdir(parents=True,exist_ok=True)
    print('Reading new model scores and the training measurements...',flush=True)
    with (DATA/'parents.csv').open(newline='') as f:parents=list(csv.DictReader(f))
    with gzip.open(DATA/'structure-annotations.json.gz','rt') as f:annotations=json.load(f)
    raw=read_gz_map('spurs.csv.gz','raw_spurs')
    cohort=[r for r in parents if 'HHHH' in r['dssp']]
    names={s:[r['parent'] for r in cohort if r['split']==s] for s in ('train','val','test')}
    if [len(names[k]) for k in ('train','val','test')]!=[194,21,22]:raise ValueError('Unexpected cohort')
    pools={r['parent']:make_candidates(r['sequence'],annotations[r['parent']],raw[r['parent']]) for r in cohort}
    del raw
    train=read_gz_map('train-measurements.csv.gz','ddG_ML');val=read_gz_map('val-measurements.csv.gz','ddG_ML')
    if set(train)!=set(names['train']) or set(val)!=set(names['val']):raise ValueError('Unexpected assay assignments')
    small=[r['parent'] for r in cohort if r['split']=='train' and r['spurs_filter']=='removed']
    training_checks=diagnostic(names['train'],pools,train,annotations)
    dump_csv('helix-propensity-check.csv',training_checks)
    models={BASE:None}; rows=[];grid=[]
    print('Fitting residual corrections and selecting penalties on validation proteins...',flush=True)
    for model,group in ((ADJUSTED,names['train']),(SENS,small)):
        candidates=ridge_candidates(group,pools,train)
        opts=[]
        for alpha,coef in candidates.items():
            score=mean(measure(top20(pools[n],coef[1:]),val[n])['hit_rate'] for n in names['val'])
            grid.append(dict(model=model,alpha=alpha,val_hit_rate=score));opts.append((score,alpha,coef))
        score,alpha,coef=max(opts,key=lambda o:o[:2]);models[model]=coef[1:]
        rows.append(dict(model=model,training_proteins=len(group),alpha=alpha,intercept=coef[0],**dict(zip(FEATURES,coef[1:]))))
    dump_csv('weights.csv',rows);dump_csv('validation.csv',grid)
    val_hits={m:mean(measure(top20(pools[n],w),val[n])['hit_rate'] for n in names['val']) for m,w in models.items()}
    picks={(n,m):top20(pools[n],w) for m,w in models.items() for n in names['test']}
    dump_csv('test-picks.csv',[dict(parent=n,method=m,edits=' '.join(es)) for (n,m),es in picks.items()])
    # Measurement values for test parents are first opened after the two main shortlists and sensitivity picks are saved.
    fingerprint=hashlib.sha256((OUT/'test-picks.csv').read_bytes()).hexdigest()
    print('Scoring frozen test recommendations and bootstrapping paired differences...',flush=True)
    test=read_gz_map('test-measurements.csv.gz','ddG_ML')
    if set(test)!=set(names['test']):raise ValueError('Unexpected test parents')
    all_labels={**train,**val,**test}
    coverage=[]
    for split,ns in names.items():
        den=sum(len(pools[n]) for n in ns); num=sum(len(all_labels[n]) for n in ns)
        coverage.append(dict(split=split,proteins=len(ns),all_candidates=den,numeric=num,coverage=num/den))
    dump_csv('candidate-coverage.csv',coverage)
    per={(n,m):measure(es,test[n]) for (n,m),es in picks.items()}
    dump_csv('per-parent.csv',[dict(parent=n,method=m,**r) for (n,m),r in per.items()])
    summaries=[];pairs=[]
    with gzip.open(DATA/'bootstrap-protein-indices.bin.gz','rb') as f:indices=f.read()
    for m in models:
        ns=names['test']; rr=[per[n,m] for n in ns]; slots=20*len(ns); num=sum(r['measured'] for r in rr)
        summaries.append(dict(model=m,nominated=slots,measured=num,coverage=num/slots,hits=sum(r['hits'] for r in rr),hit_rate=mean(r['hit_rate'] for r in rr),mean_gain=mean(r['mean_gain'] for r in rr),val_hit_rate=val_hits[m]))
        if m==BASE:continue
        swaps=[len(set(picks[n,m])-set(picks[n,BASE])) for n in ns]
        rec=dict(model=m,changed_slots_vs_spurs=sum(swaps),changed_parents_vs_spurs=sum(s>0 for s in swaps))
        for k in ('hit_rate','mean_gain'):
            d,lo,hi=bootstrap([per[n,m][k]-per[n,BASE][k] for n in ns],indices)
            rec.update({k+'_diff':d,k+'_lo':lo,k+'_hi':hi})
        pairs.append(rec)
    dump_csv('summary.csv',summaries);dump_csv('paired.csv',pairs)
    (OUT/'run-metadata.json').write_text(json.dumps(dict(split={k:len(v) for k,v in names.items()},test_picks_sha256=fingerprint,bootstrap_replicates=10000,numpy_bootstrap_seed=279),indent=2)+'\n')
    for r in summaries[:2]:
        print(f"{r['model']:16s}  hit rate {r['hit_rate']:.2%}  mean gain {r['mean_gain']:+.4f} kcal/mol  measured {r['measured']}/{r['nominated']}")
    print(f"Fitting and evaluation finished in {perf_counter()-start:.1f} seconds.",flush=True)

