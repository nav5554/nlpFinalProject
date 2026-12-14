"""Fixed-pass pilot on the frozen milestone sentence manifest. Run at the repo root."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset

import collect_rows as repo
from features import StepTracker, compute_features, load_scorer, stack_features

OUT = Path(__file__).resolve().parent
ARCHIVE = OUT.parent / 'milestone1' / 'matched'
REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'
VALIDATION_DIGEST = 'f0fba9529df89b359e71897c4c12009b0a4e4a58c56d7fb630bc500894959cdb'
repo.CHUNK = 8


@torch.inference_mode()
def decode(target, mask, policy, budget, scorer, first):
    x = target.masked_fill(mask, repo.MASK_ID)
    tracker = StepTracker()
    for step in range(budget):
        still = x == repo.MASK_ID
        conf, guess, margin, entropy = first if step == 0 else repo.predict(x)
        if policy == 'confidence':
            score = conf
        else:
            state = tracker.update(guess, conf)
            feat = compute_features(conf, margin, entropy, still, *state, step, budget,
                                    repo.WINDOW - 2 * repo.MARGIN)
            score = torch.full_like(conf, -1e9)
            score[still] = scorer(stack_features(feat, still)).float()
        remaining = still.sum(1)
        assert torch.all(remaining >= budget - step)
        k = -(-remaining // (budget - step))
        width = int(k.max())
        idx = score.masked_fill(~still, -1e9).topk(width, dim=1).indices
        commit = torch.arange(width, device=x.device) < k[:, None]
        x.scatter_(1, idx, torch.where(commit, guess.gather(1, idx), x.gather(1, idx)))
    assert not (x == repo.MASK_ID).any() and torch.equal(x[~mask], target[~mask])
    return [row[m].tolist() for row, m in zip(x.cpu(), mask.cpu(), strict=True)]


def main():
    records = json.loads((ARCHIVE / 'predictions.json').read_text())
    ds = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='validation',
                      revision=REVISION)
    assert str(ds.split) == 'validation'
    text = '\n'.join(repo.wikitext_detokenize(line) for line in ds['text']
                     if line.strip() and not line.strip().startswith('='))
    ids = repo.tok(text, verbose=False).input_ids
    digest = hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()
    assert digest == VALIDATION_DIGEST
    window = repo.WINDOW
    bounds = [p['window_start'] for p in records]
    target = torch.tensor([ids[i:i+window] for i in bounds], device=repo.device)
    pos = torch.arange(window, device=repo.device)
    mask = torch.stack([(pos >= p['gap_start']) & (pos < p['gap_start'] + p['gap_length'])
                        for p in records])
    for row, gap, record in zip(target, mask, records, strict=True):
        assert row[gap].tolist() == record['reference_ids']
    models = {p: load_scorer(ARCHIVE / 'run' / 'policies' / (p+'.pt'), repo.device)
              for p in ['lr', 'mlp']}
    first = repo.predict(target.masked_fill(mask, repo.MASK_ID))
    for guess, gap, record in zip(first[1], mask, records, strict=True):
        assert guess[gap].tolist() == record['fill_ids']['one_shot']
    print('Verified split digest, original gaps and all one-shot predictions.', flush=True)
    for budget in (2, 4, 8):
        for policy in ('confidence', 'lr', 'mlp'):
            fills = decode(target, mask, policy, budget, models.get(policy), first)
            name = f'{policy}_{budget}'
            (OUT / (name + '.json')).write_text(json.dumps(dict(zip(bounds, fills, strict=True))))
            hits = sum(a == b for fill, r in zip(fills, records, strict=True)
                       for a,b in zip(fill, r['reference_ids'], strict=True))
            print(name, hits, '/', int(mask.sum()), flush=True)


if __name__ == '__main__':
    main()
