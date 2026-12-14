"""Compare commitment rules using only frozen MDLM top guesses from the current pass."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForMaskedLM, AutoTokenizer

from features import StepTracker, compute_features, load_scorer, predict_full, stack_features

OUT = Path(__file__).resolve().parent
DATA = OUT.parent
MASK = 50257
STEPS = 8
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'
DEV_METHODS = ['confidence_plain','confidence_near','confidence_distinct','confidence_counts',
               'product_near','mlp_near','lr_near','mlp_plain','confidence_adjacent','confidence_spacing']


def detokenize(line):
    line = line.replace(' @-@ ', '-').replace(' @,@ ', ',').replace(' @.@ ', '.')
    line = re.sub(r" ('s|'re|'ve|'m|'ll|'d|n't)\b", r"\1", line)
    line = re.sub(r" ([,.:;!?])", r"\1", line)
    line = re.sub(r"\( (.*?) \)", r"(\1)", line)
    return re.sub(r" +", " ", line.replace("\xa0", " ")).strip()


def load_split(split):
    ds = load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split=split,revision=REVISION)
    assert str(ds.split)==split
    return ds['text']


def digest(ids):
    return hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest()


def make_batch(tok,split,folder):
    text = '\n'.join(detokenize(s) for s in load_split(split) if s.strip() and not s.strip().startswith('='))
    ids = tok(text,verbose=False).input_ids
    manifest = json.loads((folder/'manifest.json').read_text())
    assert manifest['split']==split and digest(ids)==manifest['digest']
    rows = manifest['rows']
    targets = torch.tensor([ids[r['window_start']:r['window_start']+256] for r in rows],device=DEVICE)
    pos = torch.arange(256,device=DEVICE)
    mask = torch.stack([(pos>=r['gap_start']) & (pos<r['gap_start']+r['gap_length']) for r in rows])
    for r,seq,gap in zip(rows,targets,mask,strict=True):
        assert seq[gap].tolist()==r['reference_ids']
        assert tok.decode(r['reference_ids']).strip()==r['sentence'].strip()
    return rows,targets.masked_fill(mask,MASK),mask


def select(order, guesses, quota, rule, committed):
    if rule == 'plain' or len(order)==quota:
        return order[:quota]
    if rule in ('distinct','counts'):
        # Each extra occurrence falls to the next priority level.
        count = Counter(committed.values()) if rule=='counts' else Counter()
        priority = {}
        for i in order:
            priority[i] = count[guesses[i]]
            count[guesses[i]] += 1
        return sorted(order,key=priority.get)[:quota]
    distance = 6 if rule=='near' else 1
    known = committed.copy() if rule=='near' else {}
    chosen, postponed = [],[]
    for i in order:
        conflict = any(j in known and (rule=='spacing' or known[j]==guesses[i])
                       for j in range(i-distance,i+distance+1))
        if conflict:
            postponed.append(i)
        else:
            chosen.append(i)
            known[i]=guesses[i]
        if len(chosen)==quota:
            break
    return chosen+postponed[:quota-len(chosen)]


def decode(model,start,gaps,first,scorers,name):
    rank,rule=name.split('_')
    assert rank in ('confidence','mlp','lr','product')
    assert rule in ('plain','adjacent','spacing','near','distinct','counts')
    x=start.clone()
    tracker=StepTracker()
    commit_steps=torch.zeros_like(x)
    committed=[{} for _ in x]
    for step in range(STEPS):
        still = x==MASK
        conf,guess,margin,entropy=first if step==0 else predict_full(model,x,MASK,8)
        scores=conf
        if rank!='confidence':
            state=tracker.update(guess,conf)
            feats=compute_features(conf,margin,entropy,still,*state,224)
            scorer=scorers['mlp' if rank=='product' else rank]
            scores=torch.zeros_like(conf)
            scores[still]=torch.sigmoid(scorer(stack_features(feats,still)).float())
            if rank=='product':
                scores=scores*conf
        scores=scores.masked_fill(~still,-1e9)
        chosen=torch.zeros(x.shape,dtype=torch.bool)
        predictions=guess.tolist()
        for i,count in enumerate(still.sum(1).tolist()):
            k=-(-count//(STEPS-step))
            assert k>0
            top=scores[i].topk(k).indices.tolist()
            order=top
            if rule!='plain' and k<count:
                priority=set(top)
                order=top+[j for j in scores[i].topk(count).indices.tolist() if j not in priority]
            picked=select(order,predictions[i],k,rule,committed[i])
            assert len(set(picked))==k
            chosen[i,picked]=True
            committed[i].update({j:predictions[i][j] for j in picked})
        chosen=chosen.to(DEVICE)
        assert not (chosen & ~still).any()
        x[chosen]=guess[chosen]
        commit_steps[chosen]=step+1
    assert torch.equal(x[~gaps],start[~gaps]) and not (x==MASK).any()
    return x,commit_steps


def save(path,rows):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(rows,ensure_ascii=False,indent=1)+'\n')
    temp.replace(path)


@torch.inference_mode()
def main(split):
    torch.manual_seed(0)
    folder=OUT/split
    folder.mkdir(exist_ok=True)
    if split=='validation':
        archive=json.loads((DATA/'milestone1/matched/predictions.json').read_text())
        cols=['window_start','gap_start','gap_length','sentence','article','reference_ids','source_row']
        save(folder/'manifest.json',dict(split=split,seed=53,
             digest='f0fba9529df89b359e71897c4c12009b0a4e4a58c56d7fb630bc500894959cdb',
             rows=[{k:r[k] for k in cols} for r in archive]))
        methods=DEV_METHODS
    else:
        lock=json.loads((OUT/'selection.json').read_text())
        assert lock['run_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        methods=lock['test_methods']
    tok=AutoTokenizer.from_pretrained('gpt2')
    model=AutoModelForMaskedLM.from_pretrained('./mdlm-local',trust_remote_code=True).to(DEVICE).eval()
    scorers={key:load_scorer(OUT/f'{key}.pt',DEVICE) for key in ('mlp','lr')}
    rows,start,mask=make_batch(tok,split,folder)
    print(split,DEVICE,len(rows),int(mask.sum()),flush=True)
    first=predict_full(model,start,MASK,8)
    for method in ['one_shot']+methods:
        path=folder/f'{method}.json'
        if path.exists():
            print('Existing',method,flush=True)
            continue
        if method=='one_shot':
            output,steps=first[1],mask.long()
        else:
            output,steps=decode(model,start,mask,first,scorers,method)
        predictions=[]
        for i,row in enumerate(rows):
            ids=output[i,mask[i]].tolist()
            predictions.append(dict(window_start=row['window_start'],fill_ids=ids,
                                    commit_steps=steps[i,mask[i]].tolist(),fill=tok.decode(ids).strip()))
        if split=='validation':
            if method=='one_shot':
                assert [p['fill_ids'] for p in predictions]==[r['fill_ids']['one_shot'] for r in archive]
            elif method in ('mlp_plain','confidence_plain','confidence_spacing','confidence_adjacent'):
                old=method.replace('adjacent','duplicate')
                previous=json.loads((DATA/'final_pass_pilot/deferral'/f'{old}.json').read_text())
                assert [p['fill_ids'] for p in predictions]==[r['fill_ids'] for r in previous]
        save(path,predictions)
        print('Verified',method,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('split',choices=['validation','test'])
    main(parser.parse_args().split)
