"""Recompute tables from saved per-position predictions and article assignments."""
import csv
import json
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parent
rows = json.loads((base.parent / 'milestone1/matched/predictions.json').read_text())
articles = np.array([r['article'] for r in rows])
ids = np.unique(articles)
draws = np.random.default_rng(53).integers(len(ids), size=(10000, len(ids)))
lengths = np.array([r['gap_length'] for r in rows])
refs = [np.array(r['reference_ids']) for r in rows]
assert len(rows) == 48 and len(ids) == 17 and lengths.sum() == 1991
summary, hits_by_key = [], {}


def cluster_sum(values):
    return np.array([values[articles == i].sum() for i in ids])


def summarize(version, setting, policy, fills, passes):
    assert len(fills) == len(rows) == len(passes)
    arrays = [np.array(f) for f in fills]
    assert all(np.array_equal(f.shape, t.shape) for f,t in zip(arrays, refs, strict=True))
    hits = np.array([sum(f == t) for f,t in zip(arrays, refs, strict=True)])
    repeats = sum(np.count_nonzero(f[1:] == f[:-1]) for f in arrays)
    summary.append(dict(version=version, setting=setting, policy=policy, passages=len(rows),
                        mask_tokens=int(lengths.sum()), hits=int(hits.sum()),
                        accuracy_pct=round(100*hits.sum()/lengths.sum(), 3),
                        mean_passes=round(np.mean(passes), 3), median_passes=np.median(passes),
                        p90_passes=np.quantile(passes, .9), repeats=int(repeats),
                        adjacent_pairs=int(lengths.sum()-len(rows)),
                        repetition_pct=round(100*repeats/(lengths.sum()-len(rows)),3)))
    hits_by_key[(version,setting,policy)] = hits


def read_new(path):
    d = json.loads(path.read_text())
    assert set(d) == {str(r['window_start']) for r in rows}
    return [d[str(r['window_start'])] for r in rows]


for policy in ('one_shot','confidence','lr','mlp','wide'):
    budget = 1 if policy == 'one_shot' else 32
    summarize('milestone', f'fixed {budget}', policy, [r['fill_ids'][policy] for r in rows], [budget]*len(rows))
for budget in (2,4,8):
    for policy in ('confidence','lr','mlp'):
        summarize('milestone', f'fixed {budget}', policy, read_new(base / f'{policy}_{budget}.json'), [budget]*len(rows))
for mode, value in [('fixed', 8), ('budget', 6.0), ('threshold', 0.5)]:
    for policy in ('confidence','lr','mlp'):
        result = read_new(base / 'adaptive' / f'{policy}_{mode}_{value}.json')
        summarize('december', f'{mode} {value}', policy,
                  [r['fill_ids'] for r in result], [r['passes'] for r in result])

def write_table(name, records):
    with (base / name).open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
write_table('results.csv',summary)
contrasts = []
denom = cluster_sum(lengths)[draws].sum(axis=1)
for (version, setting, policy), hits in hits_by_key.items():
    if policy not in ('mlp', 'wide'):
        continue
    for comparison in ('confidence','lr','one_shot'):
        key = ('milestone','fixed 1','one_shot') if comparison == 'one_shot' else (version,setting,comparison)
        deltas = hits - hits_by_key[key]
        ci = np.quantile(100*cluster_sum(deltas)[draws].sum(axis=1)/denom,[.025,.975])
        contrasts.append(dict(version=version, setting=setting, policy=policy, compared_to=comparison,
                              delta_pp=round(100*deltas.sum()/lengths.sum(),3),
                              low95=round(ci[0],3),high95=round(ci[1],3)))
write_table('paired_differences.csv',contrasts)
rep = sum(np.count_nonzero(f[1:]==f[:-1]) for f in refs)
print(f'Reference adjacent repeats: {rep} / {lengths.sum()-len(rows)}')
for r in summary:
    print(r['version'],r['setting'],r['policy'],r['hits'],r['accuracy_pct'],r['mean_passes'],r['repetition_pct'])
