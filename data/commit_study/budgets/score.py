"""Score the generated gaps, preserving each method and passage for paired comparisons."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoTokenizer
from rouge_score import rouge_scorer
from bert_score import BERTScorer

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
ENC_REV = 'fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b'
SCORER = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
METHODS = [rank+'_'+rule for rank in ('confidence','lr','mlp') for rule in ('plain','counts')]
BUDGETS = [4,8,16,32]

def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def write_csv(path, data):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    tmp.replace(path)

def read(path):
    return json.loads(path.read_text())

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def repeats(seq):
    tri=list(zip(seq,seq[1:],seq[2:]))
    return len(tri)-len(set(tri))

def compute(n,m,refs,preds,tok,bert):
    for r,p in zip(refs,preds,strict=True):
        assert r['window_start']==p['window_start']
        assert tok.decode(p['fill_ids']).strip()==p['fill']
        assert len(p['commit_steps'])==len(p['fill_ids'])==len(r['reference_ids'])==r['gap_length']
        left=r['gap_length']
        for k in range(1,n+1):
            quota=-(-left//(n-k+1))
            assert p['commit_steps'].count(k)==quota>0
            left-=quota
        assert left==0
    generated=[p['fill'] for p in preds]
    gold=[r['sentence'] for r in refs]
    fs=bert.score(generated,gold,batch_size=24)[2].tolist()
    rows=[]
    for r,p,bs in zip(refs,preds,fs,strict=True):
        hits=sum(x==y for x,y in zip(r['reference_ids'],p['fill_ids'],strict=True))
        words=re.findall(r'[^\W_]+',p['fill'].casefold())
        rouge=100.*SCORER.score(r['sentence'],p['fill'])['rougeL'].fmeasure
        assert np.isfinite(bs)
        rows.append(dict(passes=n,method=m,article=r['article'],window=r['window_start'],
                  n_tokens=r['gap_length'],hits=hits,rougeL_F1=rouge,bertscore_F1=bs,
                  repeated_phrase=int(repeats(words)>0),extra_token_trigrams=repeats(p['fill_ids'])))
    return rows

def summarize(data):
    n=len(data)
    hits=sum(r['hits'] for r in data)
    count=sum(r['n_tokens'] for r in data)
    repeated=sum(r['repeated_phrase'] for r in data)
    extra=sum(r['extra_token_trigrams'] for r in data)
    return dict(passes=data[0]['passes'],method=data[0]['method'],
        exact_pct=100*hits/count,bertscore_F1=np.mean([r['bertscore_F1'] for r in data]),
        rougeL_F1=np.mean([r['rougeL_F1'] for r in data]),repeated_sentence_pct=100*repeated/n,
        sentences=n,tokens=count,hits=hits,sentences_with_repeats=repeated,
        supplementary_token_trigram_pct=100*extra/(count-2*n))

def validate_old(m,s):
    folder='exploratory' if m=='lr_counts' else 'test'
    old=next(r for r in read_csv(STUDY/folder/'results.csv') if r['method']==m)
    rouge=next(r for r in read_csv(STUDY/'rouge_l/scores.csv') if r['method']==m)
    assert abs(s['bertscore_F1']-float(old['bertscore'])) < 1e-6
    assert abs(s['rougeL_F1']-float(rouge['mean_rougeL_F1_100'])) < 1e-9
    assert s['hits']==int(old['hits'])
    assert abs(s['supplementary_token_trigram_pct']-float(old['repeat3_pct'])) < 1e-8
    if m!='one_shot':
        oldrep=read_csv(STUDY/'report_check/occurrences.csv')
        assert s['sentences_with_repeats']==sum(int(r[m]) for r in oldrep)
    print('Reproduced saved results for',m)

def main(encoder,wait):
    if encoder is None:
        from huggingface_hub import snapshot_download
        encoder=Path(snapshot_download('distilbert/distilroberta-base',revision=ENC_REV,
                    allow_patterns=['*.json','merges.txt','model.safetensors']))
    assert sha(encoder/'model.safetensors')=='2b11ca9cf3d2cbb44cc1a93ad96aedc2894231ae6e33e2d2268c3d7b1ff97663'
    tok=AutoTokenizer.from_pretrained('gpt2')
    torch.set_num_threads(4)
    bert=BERTScorer(model_type=str(encoder),num_layers=5,device='cpu',batch_size=24,
                    use_fast_tokenizer=True,rescale_with_baseline=False,idf=False)
    manifest=STUDY/'test/manifest.json'
    assert sha(manifest)==read(STUDY/'selection.json')['manifest_sha256']
    refs=read(manifest)['rows']
    assert len(refs)==128 and sum(r['gap_length'] for r in refs)==5076 and len(set(r['article'] for r in refs))==56
    assert all(tok.decode(r['reference_ids']).strip()==r['sentence'].strip() for r in refs)
    results={}
    for n,m in [(1,'one_shot')]+[(n,m) for n in (8,4,16,32) for m in METHODS]:
        path=STUDY/'test/one_shot.json' if n==1 else ROOT/'predictions'/f'{n:02d}_{m}.json'
        if wait and not path.exists():
            deadline=time.time()+600
            while not path.exists() and time.time()<deadline:
                time.sleep(3)
        data=compute(n,m,refs,read(path),tok,bert)
        row=summarize(data)
        if n in (1,8):
            validate_old(m,row)
        print(n,m,'exact%',round(row['exact_pct'],3),'BERT',round(row['bertscore_F1'],5),
              'ROUGE-L',round(row['rougeL_F1'],3),'repeated sentences',row['sentences_with_repeats'],flush=True)
        results[n,m]=(row,data)
        ordered=[results[key] for key in sorted(results)]
        write_csv(ROOT/'results.csv',[r for r,_ in ordered])
        write_csv(ROOT/'sentences.csv',[item for _,group in ordered for item in group])
    assert len(results)==25
    print('All scores complete.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--encoder',type=Path)
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args()
    main(args.encoder,args.wait)
