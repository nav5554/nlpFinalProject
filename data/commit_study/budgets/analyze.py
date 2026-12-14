"""Rebuild point estimates and article-level paired intervals from sentence scores."""
from pathlib import Path
import csv
from collections import defaultdict
import numpy as np

HERE=Path(__file__).resolve().parent
RANKS=('confidence','lr','mlp')
PASSES=(4,8,16,32)
METHODS=tuple(f'{r}_{mode}' for r in RANKS for mode in ('plain','counts'))
METRICS={
    'exact_pct':('hits','n_tokens',100.0),
    'bertscore_F1':('bertscore_F1',None,1.0),
    'rougeL_F1':('rougeL_F1',None,1.0),
    'repeated_sentence_pct':('repeated_phrase',None,100.0),
}

def table(name):
    with (HERE/name).open() as file:
        return list(csv.DictReader(file))

def save(name,rows):
    with (HERE/name).open('w', newline='') as file:
        w=csv.DictWriter(file,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def paired_comparisons():
    for n in PASSES:
        for r in RANKS:
            yield ('rule_effect',(n,r+'_counts'),(n,r+'_plain'))
        for a in ('lr_counts','mlp_counts'):
            for b in ('confidence_counts','confidence_plain'):
                yield ('within_budget',(n,a),(n,b))
        yield ('within_budget',(n,'mlp_counts'),(n,'lr_counts'))
    for a,b in zip(PASSES[1:],PASSES[:-1]):
        for m in METHODS:
            yield ('step_change',(a,m),(b,m))
        for r in RANKS:
            yield ('half_budget_vs_confidence',(b,r+'_counts'),(a,'confidence_plain'))
    for m in METHODS:
        yield ('step_change',(32,m),(4,m))
    # Additional, exploratory comparison prompted by the observed 8- and 32-pass scores.
    for r in RANKS:
        yield ('quarter_budget_vs_confidence',(8,r+'_counts'),(32,'confidence_plain'))

def main():
    data=defaultdict(list)
    for row in table('sentences.csv'):
        data[int(row['passes']),row['method']].append(row)
    summary={(int(r['passes']),r['method']):r for r in table('results.csv')}
    assert set(data)==set(summary)=={(1,'one_shot')}|{(p,m) for p in PASSES for m in METHODS}
    control=data[1,'one_shot']
    assert len(control)==len({x['window'] for x in control})==128
    articles, group=np.unique([int(x['article']) for x in control],return_inverse=True)
    assert len(articles)==56
    draws=np.random.default_rng(53).integers(len(articles),size=(10000,len(articles)))
    def total(x):
        return np.bincount(group,weights=x)[draws].sum(1)

    est={}
    boot={}
    raw={}
    intervals=[]
    for key,rows in data.items():
        assert all((x['window'],x['article'],x['n_tokens'])==(y['window'],y['article'],y['n_tokens'])
                   for x,y in zip(rows,control,strict=True))
        for metric,(numerator,denominator,scale) in METRICS.items():
            x=np.array([float(row[numerator]) for row in rows])
            y=np.array([int(row[denominator]) if denominator else 1 for row in rows])
            observed=scale*x.sum()/y.sum()
            assert np.isclose(observed,float(summary[key][metric]),rtol=0,atol=1e-10)
            est[key,metric]=observed
            raw[key,metric]=scale*x/y
            boot[key,metric]=scale*total(x)/total(y)
            lo,hi=np.quantile(boot[key,metric],[.025,.975])
            intervals.append(dict(passes=key[0],method=key[1],metric=metric,estimate=observed,low95=lo,high95=hi))
    save('intervals.csv',intervals)
    contrasts=[]
    for kind,a,b in paired_comparisons():
        for metric in METRICS:
            d=raw[a,metric]-raw[b,metric]
            lo,hi=np.quantile(boot[a,metric]-boot[b,metric],[.025,.975])
            contrasts.append(dict(comparison=kind,passes=a[0],method=a[1],other_passes=b[0],other_method=b[1],
                                  metric=metric,difference=est[a,metric]-est[b,metric],low95=lo,high95=hi,
                                  lower=int(sum(d < -1e-9)),tie=int(sum(abs(d)<=1e-9)),higher=int(sum(d>1e-9))))
    save('contrasts.csv',contrasts)

    wide=[]
    for n in PASSES:
        for r in RANKS:
            row=dict(passes=n,ranker=r)
            for metric in METRICS:
                off=est[(n,r+'_plain'),metric]
                on=est[(n,r+'_counts'),metric]
                row.update({metric+'_off':off,metric+'_on':on,metric+'_change':on-off})
            wide.append(row)
    save('side_by_side.csv',wide)
    for metric in METRICS:
        subset=[r for r in contrasts if r['metric']==metric and r['comparison']=='rule_effect']
        sign=-1 if metric=='repeated_sentence_pct' else 1
        better=sum(sign*r['difference']>0 for r in subset)
        clear=sum(min(sign*r['low95'],sign*r['high95'])>0 for r in subset)
        print(metric,'improved',better,'of 12, intervals wholly in favorable direction',clear)
    print('Verified all point estimates and pairing. Resampled articles 10,000 times, seed 53.')

if __name__=='__main__':
    main()
