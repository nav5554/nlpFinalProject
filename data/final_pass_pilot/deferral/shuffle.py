"""Position control. Compute the analytic average over all within-sentence permutations."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
rows = json.loads((OUT.parents[1] / 'milestone1/matched/predictions.json').read_text())


def compare(hyp, ref, trim):
    stop = len(ref)-trim
    hyp,ref = hyp[trim:stop],ref[trim:stop]
    n = len(ref)
    counts = Counter(hyp)
    gold = Counter(ref)
    expected = sum(k*gold[token] for token,k in counts.items())/n
    observed = sum(a==b for a,b in zip(hyp,ref,strict=True))
    return observed,expected,observed-expected


def write(name, data):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


def main():
    ids,groups=np.unique([r['article'] for r in rows],return_inverse=True)
    draws=np.random.default_rng(53).integers(len(ids),size=(10000,len(ids)))
    def sample(v):
        return np.bincount(groups,weights=v)[draws].sum(axis=1)
    controls,contrasts=[],[]
    methods={'one_shot':[r['fill_ids']['one_shot'] for r in rows]}
    for p in ['confidence','lr','mlp']:
        for rule in ['plain','duplicate','spacing']:
            name=f'{p}_{rule}'
            data=json.loads((OUT/f'{name}.json').read_text())
            assert [r['window_start'] for r in rows]==[r['window_start'] for r in data]
            methods[name]=[r['fill_ids'] for r in data]
    for trim in (0,1):
        lengths=np.array([r['gap_length']-2*trim for r in rows])
        deltas={}
        for name,hyps in methods.items():
            parts=[compare(h,r['reference_ids'],trim) for h,r in zip(hyps,rows,strict=True)]
            hit,expected,above=np.asarray(parts).T
            deltas[name]=above
            lo,hi=np.quantile(100*sample(above)/sample(lengths),[.025,.975])
            controls.append(dict(method=name,trim_each_end=trim,tokens=lengths.sum(),
                                 observed_hits=int(hit.sum()),expected_shuffled_hits=expected.sum(),
                                 excess_hits=above.sum(),excess_pp=100*above.sum()/lengths.sum(),
                                 low95_pp=lo,high95_pp=hi))
        for name,baseline in [('mlp_plain','confidence_plain'),('mlp_plain','lr_plain'),
                              ('mlp_duplicate','mlp_plain'),('lr_duplicate','lr_plain'),
                              ('mlp_duplicate','mlp_spacing')]:
            change=deltas[name]-deltas[baseline]
            lo,hi=np.quantile(100*sample(change)/sample(lengths),[.025,.975])
            contrasts.append(dict(method=name,baseline=baseline,trim_each_end=trim,
                                  delta_excess_pp=100*change.sum()/lengths.sum(),
                                  low95_pp=lo,high95_pp=hi))
    write('shuffle.csv',controls)
    write('shuffle_contrasts.csv',contrasts)


if __name__=='__main__':
    main()
