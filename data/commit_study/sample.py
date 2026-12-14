"""Rebuild seed-0 test exposure and sample fresh, nonoverlapping sentence windows."""
import json
import random
import re
from bisect import bisect_left, bisect_right
from collections import Counter

import numpy as np
import torch
from nltk.tokenize import PunktTokenizer
from transformers import AutoTokenizer

from run import OUT, DATA, REVISION, detokenize, digest, load_split, save

SEED=4705
N=128
SIZE=256


def sample():
    tok=AutoTokenizer.from_pretrained('gpt2')
    segmenter=PunktTokenizer('english')
    edges=[0]
    paragraphs=[]
    lines=[]
    offset=0
    for i,line in enumerate(load_split('test')):
        raw=line.strip()
        if re.fullmatch(r'= [^=].*? =',raw) and offset!=edges[-1]:
            edges.append(offset)
        if not raw or raw.startswith('='):
            continue
        line=detokenize(line)
        paragraphs.append((len(edges)-1,i,line,offset))
        lines.append(line)
        offset+=len(line)+1
    text='\n'.join(lines)
    edges.append(len(text))
    encoded=tok(text,return_offsets_mapping=True,verbose=False)
    ids=encoded.input_ids
    starts,ends=zip(*encoded.offset_mapping)
    assert list(starts)==sorted(starts) and list(ends)==sorted(ends)
    cached=DATA/'wikitext2_test_ids_clean.pt'
    if cached.exists():
        assert torch.load(cached,map_location='cpu',weights_only=True).tolist()==ids
    prior=set()
    for count in (40,300):
        prior.update(random.Random(0).sample(range(0,len(ids)-SIZE), count))
    exposed_articles=set()
    occupied=np.zeros(len(ids),dtype=bool)
    for start in prior:
        occupied[start:start+SIZE]=True
        first=bisect_right(edges,starts[start])-1
        last=bisect_right(edges,ends[start+SIZE-1]-1)-1
        exposed_articles.update(range(first,last+1))
    old_sentences=set()
    for name in ('training','tuning','evaluation'):
        old_sentences.update(r['sentence'].strip() for r in json.loads((DATA/'milestone1/matched'/f'{name}_sample.json').read_text()))
    pool=[]
    for article,row,line,offset in paragraphs:
        for lo,hi in list(segmenter.span_tokenize(line))[1:-1]:
            a,b=offset+lo,offset+hi
            sentence=text[a:b].strip()
            if sentence in old_sentences or not re.search(r"""[.!?]["'’”)]*$""",sentence):
                continue
            left=bisect_right(ends,a)
            right=bisect_left(starts,b)
            n=right-left
            if not 32<=n<=64 or tok.decode(ids[left:right]).strip()!=sentence:
                continue
            start=left-(SIZE-n)//2
            end=start+SIZE
            if start<0 or end>len(ids) or starts[start]<edges[article] or ends[end-1]>edges[article+1]:
                continue
            if occupied[start:end].any():
                continue
            pool.append(dict(article=article,source_row=row,window_start=start,gap_start=left-start,
                             gap_length=n,sentence=sentence,reference_ids=ids[left:right]))
    rng=random.Random(SEED)
    rng.shuffle(pool)
    articles=Counter()
    taken=set()
    selected=[]
    for cap in range(1,5):
        for r in pool:
            start=r['window_start']
            if r['sentence'] in taken or occupied[start:start+SIZE].any() or articles[r['article']]>=cap:
                continue
            selected.append(r)
            articles[r['article']]+=1
            occupied[start:start+SIZE]=True
            taken.add(r['sentence'])
            if len(selected)==N:
                break
        if len(selected)==N:
            break
    selected.sort(key=lambda r:r['window_start'])
    assert all(abs(r['window_start']-old)>=SIZE for r in selected for old in prior)
    assert all(b['window_start']-a['window_start']>=SIZE for a,b in zip(selected,selected[1:]))
    report=dict(split='test',revision=REVISION,seed=SEED,digest=digest(ids),clean_tokens=len(ids),
                available_candidates=len(pool),sentences=len(selected),articles=len(articles),
                masked_tokens=sum(r['gap_length'] for r in selected),
                min_gap=min(r['gap_length'] for r in selected),max_gap=max(r['gap_length'] for r in selected),
                historically_exposed_articles=len(set(articles)&exposed_articles),
                historical_windows=len(prior),overlapping_windows=0)
    print(json.dumps(report,indent=2))
    folder=OUT/'test'
    folder.mkdir(exist_ok=True)
    save(folder/'manifest.json',dict(**report,excluded_starts=sorted(prior),rows=selected))


if __name__=='__main__':
    sample()
