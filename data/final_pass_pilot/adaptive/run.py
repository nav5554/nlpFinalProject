"""Run the December decoder with an explicitly verified sentence manifest."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForMaskedLM

from features import StepTracker, compute_features, load_scorer, predict_full, stack_features

OUT = Path(__file__).resolve().parent
archive = OUT.parents[1] / 'milestone1' / 'matched'
refs = json.loads((archive / 'predictions.json').read_text())
source = OUT / 'code' / 'sanity_check.py'
# Import the exact decoding functions without triggering the script's multi-span test run.
names = {'wikitext_detokenize', 'dist_to_known', 'predict', 'commit_probability', 'decode'}
tree = ast.parse(source.read_text())
functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
assert {f.name for f in functions} == names
import re
exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'))

device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
CHUNK, MASK_ID, MARGIN, MAX_PASSES = 8, 50257, 16, 128
STEPS = 8
torch.manual_seed(0)
model = AutoModelForMaskedLM.from_pretrained('./mdlm-local', trust_remote_code=True).to(device).eval()
tok = AutoTokenizer.from_pretrained('gpt2')
ds = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='validation',
                  revision='b08601e04326c79dfdd32d625aee71d232d685c3')
assert str(ds.split) == 'validation'
ids = tok('\n'.join(wikitext_detokenize(line) for line in ds['text']
                    if line.strip() and not line.strip().startswith('=')), verbose=False).input_ids
assert hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest() == 'f0fba9529df89b359e71897c4c12009b0a4e4a58c56d7fb630bc500894959cdb'
targets = torch.tensor([ids[r['window_start']:r['window_start']+256] for r in refs], device=device)
pos = torch.arange(256, device=device)
mask = torch.stack([(pos >= r['gap_start']) & (pos < r['gap_start']+r['gap_length']) for r in refs])
masked = targets.masked_fill(mask, MASK_ID)
SCORERS = {p: load_scorer(OUT / 'policies' / (p+'.pt'), device) for p in ('lr','mlp')}
print('Device:', device, 'rows:', len(refs), 'tokens:', int(mask.sum()), flush=True)
with torch.inference_mode():
    _,initial,_,_ = predict(masked)
    for i,r in enumerate(refs):
        assert targets[i][mask[i]].tolist() == r['reference_ids']
        assert initial[i][mask[i]].tolist() == r['fill_ids']['one_shot']
    for mode, value in [('fixed', 8), ('budget', 6.0), ('threshold', 0.5)]:
        for policy in ('confidence','lr','mlp'):
            kwargs = {} if mode == 'fixed' else {mode: value}
            filled, passes = decode(masked, policy, mode, **kwargs)
            assert not (filled == MASK_ID).any() and torch.equal(filled[~mask], targets[~mask])
            assert torch.all((passes >= 1) & (passes <= mask.sum(1)))
            if mode == 'fixed':
                assert (passes == STEPS).all()
            name = f'{policy}_{mode}_{value}'
            rows = {r['window_start']: {'fill_ids': filled[i][mask[i]].tolist(), 'passes': int(passes[i])}
                    for i,r in enumerate(refs)}
            (OUT / (name+'.json')).write_text(json.dumps(rows))
            print(name, 'hits', int((filled[mask]==targets[mask]).sum()), 'mean passes',
                  round(passes.float().mean().item(),3), flush=True)
