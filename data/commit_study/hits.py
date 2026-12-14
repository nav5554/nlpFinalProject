"""Exploratory attribution of exact matches to GPT-2 token types from saved outputs."""
import csv
import json
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
TEST = BASE / 'test'
refs = json.loads((TEST/'manifest.json').read_text())['rows']
gold = Counter(x for r in refs for x in r['reference_ids'])
methods = {}
for folder in (TEST, BASE/'exploratory'):
    if not (folder/'results.csv').exists():
        continue
    for m in csv.DictReader((folder/'results.csv').open()):
        method = m['method']
        if method in methods:
            continue
        fills=json.loads((folder/f'{method}.json').read_text())
        hits=Counter()
        for r,p in zip(refs,fills,strict=True):
            assert p['window_start']==r['window_start']
            hits.update(x for x,y in zip(r['reference_ids'],p['fill_ids'],strict=True) if x==y)
        assert hits.total()==int(m['hits'])
        methods[method]=hits

with (BASE/'hit_breakdown.csv').open('w',newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['gpt2_id','reference_frequency',*methods,'mlp_minus_confidence'])
    for t,n in gold.most_common():
        writer.writerow([t,n,*(hits[t] for hits in methods.values()),methods['mlp_plain'][t]-methods['confidence_plain'][t]])

# GPT-2 ID 262 decodes to ' the' and ID 11 to ','.
print('Method, all exact hits, lowercase the with leading space, comma, remaining hits')
for name,hits in methods.items():
    print(name,hits.total(),hits[262],hits[11],hits.total()-hits[262]-hits[11])
