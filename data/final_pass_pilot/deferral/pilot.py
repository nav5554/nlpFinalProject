"""Eight passes, changing only which current top guesses get committed together."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForMaskedLM, AutoTokenizer

from features import StepTracker, compute_features, load_scorer, predict_full, stack_features

OUT = Path(__file__).resolve().parent
ADAPTIVE = OUT.parent / 'adaptive'
ARCHIVE = OUT.parents[1] / 'milestone1/matched'
MASK_ID = 50257
STEPS = 8
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'


def batch(tokenizer, rows):
    # Use the original evidence branch's precise detokenization function.
    import ast
    import re
    module = ast.parse((ADAPTIVE / 'code/sanity_check.py').read_text())
    fn = next(f for f in module.body if isinstance(f, ast.FunctionDef) and f.name == 'wikitext_detokenize')
    scope = {'re': re}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'wikitext_detokenize', 'exec'), scope)
    ds = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='validation', revision=REVISION)
    assert str(ds.split) == 'validation'
    text = '\n'.join(scope['wikitext_detokenize'](line) for line in ds['text']
                     if line.strip() and not line.strip().startswith('='))
    ids = tokenizer(text, verbose=False).input_ids
    digest = hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest()
    assert digest == 'f0fba9529df89b359e71897c4c12009b0a4e4a58c56d7fb630bc500894959cdb'
    targets = torch.tensor([ids[r['window_start']:r['window_start']+256] for r in rows],device=DEVICE)
    pos = torch.arange(256,device=DEVICE)
    mask = torch.stack([(pos>=r['gap_start']) & (pos<r['gap_start']+r['gap_length']) for r in rows])
    for i,r in enumerate(rows):
        assert targets[i,mask[i]].tolist()==r['reference_ids']
    return targets.masked_fill(mask,MASK_ID),mask


def choose(order, guesses, quota, rule):
    if rule == 'plain':
        return order[:quota]
    selected = set()
    skipped = []
    for pos in order:
        conflict = any(other in selected and (rule=='spacing' or guesses[pos]==guesses[other])
                       for other in (pos-1, pos+1))
        if conflict:
            skipped.append(pos)
        else:
            selected.add(pos)
        if len(selected)==quota:
            break
    # When there are too few alternatives, fill the quota in the original order.
    return list(selected) + skipped[:quota-len(selected)]


def decode(model, start, mask, first_prediction, scorer, rule):
    x = start.clone()
    tracker = StepTracker()
    steps = torch.zeros_like(x)
    for step in range(STEPS):
        still = x == MASK_ID
        conf, guess, margin, entropy = first_prediction if step == 0 else predict_full(model,x,MASK_ID,8)
        scores = conf
        if scorer is not None:
            state = tracker.update(guess,conf)
            feat = compute_features(conf,margin,entropy,still,*state,224)
            scores = torch.zeros_like(conf)
            scores[still] = torch.sigmoid(scorer(stack_features(feat,still)).float())
        scores = scores.masked_fill(~still,-1e9)
        remaining = still.sum(1).tolist()
        choices = torch.zeros_like(x,device='cpu',dtype=torch.bool)
        guesses = guess.tolist()
        for i,count in enumerate(remaining):
            quota = -(-count//(STEPS-step))
            assert quota>0
            # Match the repository's selection, including its tie breaking.
            top = scores[i].topk(quota).indices.tolist()
            order = top
            if rule != 'plain' and quota<count:
                top_set = set(top)
                order = top + [j for j in scores[i].topk(count).indices.tolist() if j not in top_set]
            selected = choose(order,guesses[i],quota,rule)
            assert len(set(selected))==quota
            choices[i,selected] = True
        chosen = choices.to(DEVICE)
        assert not (chosen & ~still).any()
        steps[chosen] = step+1
        x[chosen] = guess[chosen]
    assert torch.equal(x[~mask],start[~mask]) and not (x==MASK_ID).any()
    return x,steps


@torch.inference_mode()
def main():
    torch.manual_seed(0)
    rows = json.loads((ARCHIVE/'predictions.json').read_text())
    tok = AutoTokenizer.from_pretrained('gpt2')
    model = AutoModelForMaskedLM.from_pretrained('./mdlm-local', trust_remote_code=True).to(DEVICE).eval()
    initial,mask = batch(tok,rows)
    first_prediction = predict_full(model,initial,MASK_ID,8)
    for i,r in enumerate(rows):
        assert first_prediction[1][i,mask[i]].tolist()==r['fill_ids']['one_shot']
    print(DEVICE, len(rows), int(mask.sum()), 'validated one-shot outputs',flush=True)
    for policy in ['mlp','confidence','lr']:
        scorer = None if policy=='confidence' else load_scorer(ADAPTIVE/'policies'/f'{policy}.pt',DEVICE)
        old = json.loads((ADAPTIVE/f'{policy}_fixed_8.json').read_text())
        for rule in ['plain','duplicate','spacing']:
            filled,steps = decode(model,initial,mask,first_prediction,scorer,rule)
            outputs = []
            for i,r in enumerate(rows):
                ids = filled[i,mask[i]].tolist()
                if rule=='plain':
                    assert ids == old[str(r['window_start'])]['fill_ids']
                outputs.append(dict(window_start=r['window_start'],article=r['article'],fill_ids=ids,
                                    commit_steps=steps[i,mask[i]].tolist(),fill=tok.decode(ids).strip()))
            (OUT/f'{policy}_{rule}.json').write_text(json.dumps(outputs,ensure_ascii=False))
            print(policy,rule,'saved',flush=True)


if __name__=='__main__':
    main()
