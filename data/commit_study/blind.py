"""Generate a supplementary, method-blinded reading set. Does not supply ratings."""
import json
import random
import html
from collections import defaultdict
from transformers import AutoTokenizer
from run import OUT, detokenize, digest, load_split

folder=OUT/'test'
manifest=json.loads((folder/'manifest.json').read_text())
tokenizer=AutoTokenizer.from_pretrained('gpt2')
text='\n'.join(detokenize(s) for s in load_split('test') if s.strip() and not s.strip().startswith('='))
ids=tokenizer(text,verbose=False).input_ids
assert digest(ids)==manifest['digest']
rng=random.Random(4706)
groups=defaultdict(list)
for i,r in enumerate(manifest['rows']):
    groups[r['article']].append(i)
chosen=[rng.choice(groups[a]) for a in rng.sample(sorted(groups),24)]
methods=['confidence_plain','confidence_counts']
preds={m:json.loads((folder/f'{m}.json').read_text()) for m in methods}
flips=[0,1]*12
rng.shuffle(flips)
out=['# Which completion fits the passage?', '',
     'Read the context on both sides of the blank. Decide independently which option reads more naturally and which fits the context better. Use A, B, tie or neither for each question. Record ties and failures. This review assesses readability and contextual fit. It cannot verify factual accuracy. Complete all 24 pairs before opening the key.', '',
     'Each reader can use a separate copy. Record choices before comparing notes.']
key=['pair,article,window_start,A,B']
def display(s):
    return html.escape(' '.join(s.split())).replace('*',r'\*').replace('_',r'\_')
for j,(i,flip) in enumerate(zip(chosen,flips,strict=True),1):
    r=manifest['rows'][i]
    lo=r['window_start']+r['gap_start']
    hi=lo+r['gap_length']
    assert ids[lo:hi]==r['reference_ids']
    a,b=methods[flip],methods[1-flip]
    key.append(f"{j},{r['article']},{r['window_start']},{a},{b}")
    out.extend(['',f'## Pair {j}', '',
        '…'+display(tokenizer.decode(ids[lo-65:lo]))+' **[missing sentence]** '+display(tokenizer.decode(ids[hi:hi+65]))+'…','',
        '**A**  '+display(preds[a][i]['fill']),'','**B**  '+display(preds[b][i]['fill']),'',
        'More natural ____    Better fit ____    Notes ____'])
(OUT/'reading.md').write_text('\n'.join(out)+'\n')
(OUT/'reading_key.csv').write_text('\n'.join(key)+'\n')
print('Pairs',len(chosen),'articles',len(set(manifest['rows'][i]['article'] for i in chosen)))
print('Examples in the report included',set(manifest['rows'][i]['window_start'] for i in chosen)&{3655,55691})
