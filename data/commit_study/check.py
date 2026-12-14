"""Audit the locked comparison from the saved token IDs and check word-level repetition."""
import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

BASE=Path(__file__).resolve().parent
TEST=BASE/'test'


def read(path):
    return json.loads(path.read_text())


def repeated(seq):
    grams=Counter(zip(seq,seq[1:],seq[2:]))
    return sum(n-1 for n in grams.values()),sum(grams.values())


def audit():
    lock=read(BASE/'selection.json')
    hashes={'run.py':'run_sha256','protocol.txt':'protocol_sha256','evaluate.py':'evaluation_sha256',
            'test/manifest.json':'manifest_sha256','validation/results.csv':'dev_table_sha256'}
    for path,key in hashes.items():
        assert hashlib.sha256((BASE/path).read_bytes()).hexdigest()==lock[key]
    manifest=read(TEST/'manifest.json')
    rows=manifest['rows']
    assert len(rows)==manifest['sentences']==len(set(r['sentence'] for r in rows))
    starts=[r['window_start'] for r in rows]
    assert all(b-a>=256 for a,b in zip(starts,starts[1:]))
    prior={i for count in (40,300) for i in random.Random(0).sample(range(manifest['clean_tokens']-256),count)}
    assert all(abs(i-j)>=256 for i in starts for j in prior)
    assert len(prior)==manifest['historical_windows']
    ids,group=np.unique([r['article'] for r in rows],return_inverse=True)
    assert len(ids)==manifest['articles']
    draws=np.random.default_rng(53).integers(len(ids),size=(10000,len(ids)))
    def clustered(vals):
        return np.bincount(group,weights=vals)[draws].sum(1)
    metrics={r['method']:r for r in csv.DictReader((TEST/'results.csv').open())}
    assert set(metrics)==set(lock['test_methods'])|{'one_shot'}
    words={}
    for method,m in metrics.items():
        out=read(TEST/f'{method}.json')
        assert len(out)==len(rows)
        assert [r['window_start'] for r in out]==starts
        pairs=[(r['reference_ids'],s['fill_ids']) for r,s in zip(rows,out)]
        assert all(len(ref)==len(pred) for ref,pred in pairs)
        assert sum(x==y for ref,pred in pairs for x,y in zip(ref,pred))==int(m['hits'])
        n=sum(len(pred) for ref,pred in pairs)
        n3=sum(repeated(pred)[0] for ref,pred in pairs)
        assert n==manifest['masked_tokens']==int(m['tokens'])
        assert n3==int(m['extra3'])
        assert abs(100*n3/(n-2*len(rows))-float(m['repeat3_pct']))<1e-8
        vals=np.array([repeated(re.findall(r"[^\W_]+",s['fill'].casefold())) for s in out])
        words[method]=vals
    ref_words=np.array([repeated(re.findall(r"[^\W_]+",r['sentence'].casefold())) for r in rows])
    words['reference']=ref_words
    baseline=words['confidence_plain']
    boot0=100*clustered(baseline[:,0])/clustered(baseline[:,1])
    report={}
    for name,vals in words.items():
        boot=100*clustered(vals[:,0])/clustered(vals[:,1])
        report[name]=dict(extra_word_trigrams=int(vals[:,0].sum()),total_word_trigrams=int(vals[:,1].sum()),
                          pct=100*vals[:,0].sum()/vals[:,1].sum(),
                          delta95_vs_confidence_pp=np.quantile(boot-boot0,[.025,.975]).tolist())
    (TEST/'word_check.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Verified all selection hashes, per-window identifiers, exclusion windows, hits and repeated trigrams.')
    print('Additional lowercase word-trigram sensitivity check, excluding punctuation and splitting on nonalphanumeric characters.')
    for name,result in report.items():
        print(name,round(result['pct'],3))


if __name__=='__main__':
    audit()
