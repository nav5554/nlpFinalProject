"""Exploratory checks for the report, using saved predictions only.

Run in the original project checkout with Python 3.12 and NumPy, for example
uv run --no-project --python 3.12 --with numpy==2.5.4 python data/ta_review/paired_checks.py

'Off' and 'on' denote the count rule. Reported differences in exact accuracy
are percentage points. 'Change' subtracts the off contrast from the on contrast
using unrounded values. The intervals use 10,000 paired article bootstrap draws
(seed 53), recomputing denominators. They are descriptive, with no adjustment
for multiple comparisons. First-pass postponement counts compare the reference
ID against both final fills at positions committed on the first pass under the
plain ranker and subsequently committed later under the rule. Postponement also
changes other commitments so these comparisons cannot isolate individual causes.
"""
from pathlib import Path
from collections import Counter
import numpy as np
import json

root = Path(__file__).resolve().parents[1] / "commit_study"
def read(path):
    return json.loads((root/path).read_text())
refs = read("test/manifest.json")["rows"]
assert len(refs) == 128 and sum(len(row["reference_ids"]) for row in refs)==5076
articles,ix = np.unique([r["article"] for r in refs],return_inverse=True)
n=len(articles)
assert n==56
draw=np.random.default_rng(53).integers(n,size=(10000,n))
def by_article(x):
    return np.bincount(ix,weights=x,minlength=n)
def contrast(num,den):
    num,den=by_article(num),by_article(den)
    estimate=100*num.sum()/den.sum()
    lo,hi=np.quantile(100*num[draw].sum(1)/den[draw].sum(1),[.025,.975])
    return f"{estimate:+.2f} [{lo:+.2f}, {hi:+.2f}]"
lengths=np.array([r['gap_length'] for r in refs])
for steps in (4,8,16,32):
    hits={}
    for policy in ('confidence','lr','mlp'):
        counts=Counter()
        for version in ('plain','counts'):
            rows=read('budgets/predictions/%02d_%s_%s.json'%(steps,policy,version))
            for r,p in zip(refs,rows,strict=True):
                assert r['window_start']==p['window_start'] and len(r['reference_ids'])==len(p['fill_ids'])
            hits[policy,version]=np.array([sum(u==v for u,v in zip(r['reference_ids'],p['fill_ids'])) for r,p in zip(refs,rows)])
            if version=='plain':baseline=rows
        if steps==8:
            for r,x,y in zip(refs,baseline,rows,strict=True):
                for ref,p,q,s,t in zip(r['reference_ids'],x['fill_ids'],y['fill_ids'],x['commit_steps'],y['commit_steps'],strict=True):
                    if s==1 and t>1:
                        counts['unchanged' if p==q else 'lost' if p==ref else 'gained' if q==ref else 'both wrong']+=1
            print(policy,"first-pass postponements",sum(counts.values()),dict(counts))
    for other in ('confidence','lr'):
        off=hits['mlp','plain']-hits[other,'plain']
        on=hits['mlp','counts']-hits[other,'counts']
        print(steps,"MLP minus",other,"off",contrast(off,lengths),"on",contrast(on,lengths),"change",contrast(on-off,lengths))
