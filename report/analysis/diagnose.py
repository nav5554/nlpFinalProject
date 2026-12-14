"""Check placement, early duplicate commitments and the case study against saved outputs."""
import csv, json
from pathlib import Path
from collections import Counter
ROOT=Path('data/commit_study')
B=ROOT/'budgets'
refs=json.loads((ROOT/'test/manifest.json').read_text())['rows']
scores={(x['method'],int(x['window'])):x for x in csv.DictReader((B/'sentences.csv').open()) if x['passes']=='8'}
methods=[m+'_'+r for m in ['confidence','lr','mlp'] for r in ['plain','counts']]
for method in methods:
    rows=json.loads((B/'predictions'/('08_'+method+'.json')).read_text())
    other=total=duplicates=changes=reconsider=0
    shuffled=hits=0
    for ref,row in zip(refs,rows,strict=True):
        w=ref['window_start']
        assert row['window_start']==w
        ids=row['fill_ids']
        first=[t for t,s in zip(ids,row['commit_steps']) if s==1]
        total+=len(first)
        duplicates+=len(first)-len(set(first))
        other+=len(first)!=len(set(first))
        counts=Counter(ids)
        gold=ref['reference_ids']
        hits+=sum(i==j for i,j in zip(ids,gold))
        shuffled+=sum(counts[t] for t in gold)/len(gold)
        if method.endswith('counts'):
            before=plain[w]
            for s,u,x,y in zip(before['commit_steps'],row['commit_steps'],before['fill_ids'],ids):
                if s==1 and u>1:
                    reconsider+=1
                    changes+=x!=y
        if w in [3655,55691] and method[:2]!='lr':
            score=scores[(method,w)]
            print(w,row['fill'],{k:score[k] for k in ['hits','repeated_phrase','extra_token_trigrams']})
    if method.endswith('plain'):
        plain={p['window_start']:p for p in rows}
    print(method,'duplicate first',duplicates,'/',total,'in',other,'sentences','changes',changes,'of',reconsider,'hits',hits,'shuffle %.2f excess %.2f'%(shuffled,hits-shuffled))
