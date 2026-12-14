"""Verify saved predictions and aggregates without a GPU or third-party packages."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics

OUT=Path(__file__).resolve().parent
STUDY=OUT.parent
PREDS=OUT/'predictions'
def read(path):
    return json.loads(path.read_text())

def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rouge(reference,generated):
    # Independent dynamic-programming longest common subsequence.
    a,b=[re.findall('[a-z0-9]+',s.lower()) for s in (reference,generated)]
    previous=[0]*(len(b)+1)
    for word in a:
        current=[0]
        for i,other in enumerate(b):
            current.append(previous[i]+1 if word==other else max(previous[i+1], current[-1]))
        previous=current
    return 200*previous[-1]/(len(a)+len(b))

def repetition(fill):
    words=re.findall(r'[^\W_]+',fill.casefold())
    return int(any(n>1 for n in Counter(zip(words,words[1:],words[2:])).values()))

def main():
    sig=read(PREDS/'signature.json')['sha256']
    assert all(digest(STUDY/k)==sig[k] for k in ['features.py','lr.pt','mlp.pt','run.py'])
    manifest=STUDY/'test/manifest.json'
    assert digest(manifest)==sig['manifest.json']==read(STUDY/'selection.json')['manifest_sha256']
    meta=read(manifest)
    refs=meta['rows']
    assert meta['split']=='test' and meta['seed']==4705
    assert len(refs)==len(set(r['window_start'] for r in refs))==128
    assert all(b['window_start']>=a['window_start']+256 for a,b in zip(refs,refs[1:]))
    assert all(abs(r['window_start']-start)>=256 for r in refs for start in meta['excluded_starts'])
    assert sum(r['gap_length'] for r in refs)==5076
    assert len({r['article'] for r in refs})==56
    records=defaultdict(list)
    for s in rows(OUT/'sentences.csv'):
        records[int(s['passes']),s['method']].append(s)
    summary={(int(s['passes']),s['method']):s for s in rows(OUT/'results.csv')}
    assert set(summary)==set(records)=={(1,'one_shot')}|{(p,m+'_'+mode) for p in (4,8,16,32)
                                    for m in ['confidence','lr','mlp'] for mode in ['plain','counts']}
    extras=[]
    for key,total in sorted(summary.items()):
        n,m=key
        src=STUDY/'test/one_shot.json' if n==1 else PREDS/f'{n:02d}_{m}.json'
        preds=read(src)
        if n==8:
            old=STUDY/('exploratory' if m=='lr_counts' else 'test')/f'{m}.json'
            assert preds==read(old)
        scores=records[key]
        hit_types=Counter()
        loops=0
        for g,p,s in zip(refs,preds,scores,strict=True):
            assert g['window_start']==p['window_start']==int(s['window'])
            assert g['article']==int(s['article'])
            ids=p['fill_ids']
            length=g['gap_length']
            assert length==len(ids)==len(g['reference_ids'])==len(p['commit_steps'])==int(s['n_tokens'])
            assert all(0<=x<50257 for x in ids)
            quotient,rem=divmod(length,n)
            assert Counter(p['commit_steps'])=={i:quotient+int(i<=rem) for i in range(1,n+1)}
            matches=[x for x,y in zip(ids,g['reference_ids']) if x==y]
            hit_types.update(matches)
            assert len(matches)==int(s['hits'])
            assert repetition(p['fill'])==int(s['repeated_phrase'])
            extra=sum(c-1 for c in Counter(zip(ids,ids[1:],ids[2:])).values())
            assert extra==int(s['extra_token_trigrams'])
            loops+=extra
            assert abs(rouge(g['sentence'],p['fill'])-float(s['rougeL_F1']))<1e-9
        assert sum(hit_types.values())==int(total['hits'])
        for col in ['bertscore_F1','rougeL_F1']:
            assert abs(statistics.mean(float(s[col]) for s in scores)-float(total[col]))<1e-9
        count=sum(int(s['repeated_phrase']) for s in scores)
        assert count==int(total['sentences_with_repeats'])
        assert 100*count/128==float(total['repeated_sentence_pct'])
        assert abs(100*sum(hit_types.values())/5076-float(total['exact_pct']))<1e-9
        assert abs(100*loops/4820-float(total['supplementary_token_trigram_pct']))<1e-9
        extras.append([n,m,sum(hit_types.values()),hit_types[262],hit_types[11],
                       sum(hit_types.values())-hit_types[262]-hit_types[11]])
    with (OUT/'hit_types.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['passes','method','exact_hits','lowercase_the_with_space','comma','all_other_hits'])
        w.writerows(extras)
    print('All 3,200 outputs passed alignment, quota, exact match, repetition and independent ROUGE-L checks.')
    print('BERTScore means verified using saved per-sentence scores. Run score.py to rerun the encoder.')
    print('All six 8-pass runs exactly reproduce the original token IDs, text and commitment steps.')

if __name__=='__main__':
    main()
