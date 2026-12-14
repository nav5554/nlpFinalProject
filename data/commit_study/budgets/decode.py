"""Re-run the original whole-sentence experiment at four step budgets."""
import argparse
from pathlib import Path
import sys
import hashlib
import json
import time

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
sys.path.insert(0, str(STUDY))
import torch
import transformers
import run as base

def sha(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):
    return json.loads(p.read_text())

def verify(rows, result, n, tokenizer):
    for r, p in zip(rows,result,strict=True):
        assert r['window_start']==p['window_start']
        length=r['gap_length']
        assert length==len(p['fill_ids'])==len(p['commit_steps'])>=n
        assert tokenizer.decode(p['fill_ids']).strip()==p['fill']
        assert base.MASK not in p['fill_ids']
        left=length
        for step in range(1,n+1):
            quota=-(-left//(n-step+1))
            assert quota==p['commit_steps'].count(step)>0
            left-=quota
        assert left==0

def headings_only_in_gap(model):
    """Project only central 64 positions to vocabulary after all attention layers.
    All eligible gaps fit in this range. Values outside it are never candidates.
    Preserve shapes and compare all 8-step outputs to the original full readout.
    """
    underlying=base.predict_full
    def center(module,args):
        return (args[0][:,96:160,:].contiguous(),)
    model.backbone.output_layer.linear.register_forward_pre_hook(center)
    def predict(m, x, mask, chunk):
        a=underlying(m,x,mask,chunk)
        return tuple(torch.nn.functional.pad(t,(96,96)) for t in a)
    base.predict_full=predict

@torch.inference_mode()
def main(full):
    torch.manual_seed(0)
    print('PyTorch',torch.__version__,'Transformers',transformers.__version__,'device',base.DEVICE,'full_readout',full)
    lock=read(STUDY/'selection.json')
    assert sha(STUDY/'run.py')==lock['run_sha256']
    assert sha(STUDY/'test/manifest.json')==lock['manifest_sha256']
    files=[STUDY/n for n in ('features.py','mlp.pt','lr.pt','run.py','test/manifest.json')]+[Path('mdlm-local/model.safetensors')]
    hashes={f.name:sha(f) for f in files}
    assert hashes['model.safetensors']=='47149e73f7552f39ea9776dbe74d925d25237bcf2ed2e2ec03cdff9d51c82aa4'
    signature=dict(sha256=hashes,torch=str(torch.__version__),transformers=transformers.__version__,
                   device=base.DEVICE,seed=0,full_readout=full)
    print(signature)
    tok=transformers.AutoTokenizer.from_pretrained('gpt2')
    rows,start,mask=base.make_batch(tok,'test',STUDY/'test')
    assert len(rows)==128 and int(mask.sum())==5076
    assert all(96<=r['gap_start'] and r['gap_start']+r['gap_length']<=160 and r['gap_length']>=32 for r in rows)
    mdl=transformers.AutoModelForMaskedLM.from_pretrained('./mdlm-local',trust_remote_code=True).to(base.DEVICE).eval()
    scorers={key:base.load_scorer(STUDY/f'{key}.pt',base.DEVICE) for key in ('lr','mlp')}
    if not full:
        headings_only_in_gap(mdl)
    first=base.predict_full(mdl,start,base.MASK,8)
    one=read(STUDY/'test/one_shot.json')
    verify(rows,one,1,tok)
    assert all(first[1][i,mask[i]].tolist()==p['fill_ids'] for i,p in enumerate(one))
    print('First guesses matched all 5,076 tokens.')
    dest=ROOT/'predictions'
    dest.mkdir(exist_ok=True)
    if (dest/'signature.json').exists():
        assert read(dest/'signature.json')==signature
    else:
        base.save(dest/'signature.json',signature)
    for n in (8,4,16,32):
        base.STEPS=n
        for m in ('confidence_plain','confidence_counts','lr_plain','lr_counts','mlp_plain','mlp_counts'):
            path=dest/f'{n:02d}_{m}.json'
            clock=time.time()
            if path.exists():
                result=read(path)
                verify(rows,result,n,tok)
                print('Resumed',n,m)
            else:
                print('Running',n,m,flush=True)
                x,steps=base.decode(mdl,start,mask,first,scorers,m)
                result=[]
                for i,r in enumerate(rows):
                    ids=x[i,mask[i]].tolist()
                    result.append(dict(window_start=r['window_start'],fill_ids=ids,
                         commit_steps=steps[i,mask[i]].tolist(),fill=tok.decode(ids).strip()))
                verify(rows,result,n,tok)
            if n==8:
                prior=read(STUDY/('exploratory' if m=='lr_counts' else 'test')/f'{m}.json')
                assert prior==result, ('Replay mismatch',m,sum(a!=b for a,b in zip(prior,result)))
            if not path.exists():
                base.save(path,result)
            print('Verified',n,m,round(time.time()-clock,2),'s',flush=True)
    print('All 24 prediction files complete.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--full-readout',action='store_true')
    main(parser.parse_args().full_readout)
