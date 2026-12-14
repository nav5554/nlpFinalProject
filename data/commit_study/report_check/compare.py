"""Supplementary paired analysis and optional blinded reading, using saved outputs only."""
from pathlib import Path
import csv, hashlib, html, json, random, re
from collections import defaultdict
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
TEST=ROOT/'test'
manifest=json.loads((TEST/'manifest.json').read_text())
refs=manifest['rows']
articles,group=np.unique([r['article'] for r in refs],return_inverse=True)
assert len(articles)==56 and len(refs)==128

def repeats(text):
    words=re.findall(r'[^\W_]+',text.casefold())
    seq=list(zip(words,words[1:],words[2:]))
    return int(len(set(seq))<len(seq))

def table(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

methods=['confidence_plain','lr_plain','mlp_plain','confidence_counts','lr_counts','mlp_counts']
preds={}
events={}
for m in methods:
    predictions=json.loads(((ROOT/'exploratory' if m=='lr_counts' else TEST)/(m+'.json')).read_text())
    assert [p['window_start'] for p in predictions]==[r['window_start'] for r in refs]
    preds[m]=[p['fill'] for p in predictions]
    events[m]=np.array([repeats(s) for s in preds[m]])
table('occurrences.csv',[dict(article=r['article'],window=r['window_start'],reference=repeats(r['sentence']),
                               **{m:events[m][i] for m in methods}) for i,r in enumerate(refs)])
draws=np.random.default_rng(53).integers(len(articles),size=(10000,len(articles)))
size=np.bincount(group)[draws].sum(1)
contrasts=[]
for a,b in [('confidence_counts','confidence_plain'),('mlp_counts','confidence_plain'),
            ('mlp_counts','confidence_counts'),('mlp_counts','lr_counts')]:
    x,y=events[a],events[b]
    d=x-y
    low,high=np.quantile(100*np.bincount(group,weights=d)[draws].sum(1)/size,[.025,.975])
    contrasts.append(dict(method=a,comparison=b,method_repeats=x.sum(),comparison_repeats=y.sum(),
       method_alone_avoids=(d<0).sum(),comparison_alone_avoids=(d>0).sum(),both_repeat=(x*y).sum(),
       neither_repeats=((x+y)==0).sum(),difference_pp=100*d.mean(),low95_pp=low,high95_pp=high))
table('pairs.csv',contrasts)

def make_sheet():
    import torch
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained('gpt2',local_files_only=True)
    tokens=torch.load(ROOT.parent/'wikitext2_test_ids_clean.pt',map_location='cpu',weights_only=True).long()
    assert hashlib.sha256(tokens.numpy().tobytes()).hexdigest()==manifest['digest']
    with (ROOT/'reading_key.csv').open() as f:
        old={int(r['article']) for r in csv.DictReader(f)}
    pool=defaultdict(list)
    for i,r in enumerate(refs):
        if r['article'] not in old:
            pool[r['article']].append(i)
    rng=random.Random(4707)
    chosen=[rng.choice(pool[a]) for a in rng.sample(sorted(pool),24)]
    sides=[0,1]*12
    rng.shuffle(sides)
    methods=['confidence_plain','mlp_counts']
    lines=['# Which sentence fits?', '',
        'Read each passage with both possible completions. Judge the two questions separately. Which completion is easier to read as a grammatical sentence? Which fits the surrounding passage better? Choose A, B, tie if both work equally well, or neither if both fail. A fluent sentence can still introduce a claim that does not fit the passage.', '',
        'Each reader should fill in a separate copy independently, without looking at the key or discussing answers. Include a brief reason for tough calls. Keep every response, including neither.', '']
    key=[]
    def show(s):
        return html.escape(' '.join(s.split()),quote=False).replace('*',r'\*').replace('_',r'\_')
    for j,(i,k) in enumerate(zip(chosen,sides,strict=True),1):
        r=refs[i]
        start=r['window_start']+r['gap_start']
        end=start+r['gap_length']
        assert tokens[start:end].tolist()==r['reference_ids']
        a,b=methods[k],methods[1-k]
        key.append(dict(pair=j,window_start=r['window_start'],article=r['article'],A=a,B=b))
        lines.extend([f'## Pair {j}', '',
            '…'+show(tok.decode(tokens[start-65:start]))+' **[missing sentence]** '+show(tok.decode(tokens[end:end+65]))+'…','',
            '**A**  '+show(preds[a][i]),'','**B**  '+show(preds[b][i]),'',
            'Easier to read ____   Better fit ____   Reason ____',''])
    assert len(set(x['article'] for x in key))==24 and len(old)==24
    table('key_after_review.csv',key)
    (OUT/'reading.md').write_text('\n'.join(lines))
if __name__=='__main__':
    make_sheet()
