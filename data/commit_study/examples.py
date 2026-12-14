"""Inspect two opposite outcomes with the original visible text around each gap."""
import json
from pathlib import Path

from transformers import AutoTokenizer
from run import detokenize,digest,load_split

folder=Path(__file__).resolve().parent/'test'
manifest=json.loads((folder/'manifest.json').read_text())
refs=manifest['rows']
base=json.loads((folder/'confidence_plain.json').read_text())
new=json.loads((folder/'confidence_counts.json').read_text())
tokenizer=AutoTokenizer.from_pretrained('gpt2')
text='\n'.join(detokenize(s) for s in load_split('test') if s.strip() and not s.strip().startswith('='))
ids=tokenizer(text,verbose=False).input_ids
assert digest(ids)==manifest['digest']


def repeats(sample):
    seq=sample['fill_ids']
    triples=list(zip(seq,seq[1:],seq[2:]))
    return len(triples)-len(set(triples))


delta=[repeats(b)-repeats(n) for b,n in zip(base,new,strict=True)]
examples=[]
for reason,index in [('First passage that went from at least eight repeated triples to zero',
                      next(i for i,d in enumerate(delta) if d>=8 and repeats(new[i])==0)),
                     ('Largest increase in repeated triples',delta.index(min(delta)))]:
    r=refs[index]
    start=r['window_start']+r['gap_start']
    stop=start+r['gap_length']
    assert ids[start:stop]==r['reference_ids']
    examples.append(dict(selection=reason,window_start=r['window_start'],article=r['article'],
                         left_context=tokenizer.decode(ids[start-40:start]),missing_tokens=stop-start,
                         right_context=tokenizer.decode(ids[stop:stop+40]),reference=r['sentence'],
                         confidence=base[index]['fill'],count_rule=new[index]['fill'],
                         repeats_before=repeats(base[index]),repeats_after=repeats(new[index])))
(folder/'examples.json').write_text(json.dumps(examples,indent=2,ensure_ascii=False)+'\n')
