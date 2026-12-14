"""Evaluate only generated gap text and use paired article resampling for uncertainty."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from bert_score import BERTScorer
from transformers import AutoTokenizer

from run import OUT, STEPS, DEV_METHODS, save

METRICS = {'repeat3_pct':('extra3','triples'), 'adjacent_pct':('extra1','pairs'),
           'exact_pct':('hits','tokens'), 'bertscore':('f1','n'),
           'exact_above_shuffle_pp':('above_shuffle','tokens'),
           'looping_sentences_pct':('any_loop','n')}


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def count(ref, pred, score):
    triples=list(zip(pred,pred[1:],pred[2:]))
    extra=len(triples)-len(set(triples))
    hits=sum(a==b for a,b in zip(ref,pred,strict=True))
    gold,predicted=Counter(ref),Counter(pred)
    expected=sum(gold[k]*n for k,n in predicted.items())/len(ref)
    return dict(n=1,tokens=len(ref),hits=hits,triples=len(triples),extra3=extra,
                pairs=len(pred)-1,extra1=sum(a==b for a,b in zip(pred,pred[1:])),
                f1=float(score),above_shuffle=hits-expected,any_loop=int(extra>0))


def summarize(stats):
    totals={k:sum(r[k] for r in stats) for k in stats[0]}
    metrics={}
    for name,(num,den) in METRICS.items():
        metrics[name]=(1 if name=='bertscore' else 100)*totals[num]/totals[den]
    return {**metrics,**totals}


def paired(stats,refs,comparisons):
    articles,groups=np.unique([r['article'] for r in refs],return_inverse=True)
    samples=np.random.default_rng(53).integers(len(articles),size=(10000,len(articles)))
    def draws(a):
        return np.bincount(groups,weights=a)[samples].sum(axis=1)
    out=[]
    for method,baseline in comparisons:
        for metric,(numerator,denominator) in METRICS.items():
            values=np.array([m[numerator]-b[numerator] for m,b in zip(stats[method],stats[baseline],strict=True)])
            sizes=np.array([m[denominator] for m in stats[method]])
            scale=1 if metric=='bertscore' else 100
            boot=scale*draws(values)/draws(sizes)
            low,high=np.quantile(boot,[.025,.975])
            out.append(dict(method=method,baseline=baseline,metric=metric,
                            change=scale*values.sum()/sizes.sum(),low95=low,high95=high,
                            lower=int((values<0).sum()),same=int((values==0).sum()),higher=int((values>0).sum())))
    return out


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock_choice(summary):
    base=summary['confidence_plain']
    eligible=[m for m in DEV_METHODS if summary[m]['exact_pct']>=base['exact_pct']-1
              and summary[m]['bertscore']>=base['bertscore']-.005]
    best=min(eligible,key=lambda m:summary[m]['repeat3_pct'])
    methods=list(dict.fromkeys(['confidence_plain',best,'confidence_spacing','confidence_adjacent',
                                'mlp_plain','lr_plain','mlp_'+best.split('_')[1]]))
    # A learned winner also needs its confidence-only control.
    if best.split('_')[0]!='confidence':
        methods=list(dict.fromkeys(methods+['confidence_'+best.split('_')[1]]))
    lock=dict(selected=best,qualified_validation=eligible,test_methods=methods,
              run_sha256=sha(OUT/'run.py'),protocol_sha256=sha(OUT/'protocol.txt'),
              manifest_sha256=sha(OUT/'test/manifest.json'),evaluation_sha256=sha(OUT/'evaluate.py'),
              dev_table_sha256=sha(OUT/'validation/results.csv'))
    dest=OUT/'selection.json'
    if dest.exists():
        assert json.loads(dest.read_text())==lock
    else:
        save(dest,lock)
    print('LOCKED',best,methods,flush=True)


def main(split,model_folder):
    folder=OUT/split
    manifest=json.loads((folder/'manifest.json').read_text())
    refs=manifest['rows']
    assert manifest['split']==split
    if split=='test':
        lock=json.loads((OUT/'selection.json').read_text())
        assert lock['manifest_sha256']==sha(folder/'manifest.json')
        methods=lock['test_methods']
    else:
        methods=DEV_METHODS
    tok=AutoTokenizer.from_pretrained('gpt2')
    torch.set_num_threads(4)
    scorer=BERTScorer(model_type=str(model_folder),num_layers=5,device='cpu',batch_size=24,
                      use_fast_tokenizer=True,rescale_with_baseline=False,idf=False)
    details=[]
    all_stats={}
    summary={}
    for method in ['one_shot']+methods:
        preds=json.loads((folder/f'{method}.json').read_text())
        stats=[]
        f1=scorer.score([r['fill'] for r in preds],[r['sentence'] for r in refs],batch_size=24)[2].tolist()
        passes=1 if method=='one_shot' else STEPS
        for ref,pred,score in zip(refs,preds,f1,strict=True):
            assert ref['window_start']==pred['window_start']
            ids=pred['fill_ids']
            steps=pred['commit_steps']
            assert len(ids)==len(steps)==ref['gap_length']
            assert tok.decode(ids).strip()==pred['fill']
            assert tok.decode(ref['reference_ids']).strip()==ref['sentence']
            remaining=len(ids)
            for t in range(1,passes+1):
                k=-(-remaining//(passes-t+1))
                assert steps.count(t)==k>0
                remaining-=k
            assert remaining==0
            values=count(ref['reference_ids'],ids,score)
            stats.append(values)
            details.append(dict(method=method,article=ref['article'],window_start=ref['window_start'],
                                **values,reference=ref['sentence'],fill=pred['fill']))
        all_stats[method]=stats
        summary[method]=dict(method=method,passes=passes,**summarize(stats))
        row=summary[method]
        print(method,*(f'{row[k]:.5f}' for k in METRICS),flush=True)
    write_csv(folder/'results.csv',list(summary.values()))
    write_csv(folder/'sentence_scores.csv',details)
    contrasts=[(m,'confidence_plain') for m in methods if m!='confidence_plain']
    if split=='test':
        best=lock['selected']
        contrasts.extend((best,b) for b in methods if b not in (best,'confidence_plain'))
        mlp_version='mlp_'+best.split('_')[1]
        if mlp_version!=best:
            contrasts.append((mlp_version,'mlp_plain'))
    write_csv(folder/'differences.csv',paired(all_stats,refs,contrasts))
    if split=='validation':
        lock_choice(summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('split',choices=['validation','test'])
    parser.add_argument('--model-folder',type=Path)
    args=parser.parse_args()
    if args.model_folder is None:
        from huggingface_hub import snapshot_download
        args.model_folder=snapshot_download('distilbert/distilroberta-base',
            revision='fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b',
            allow_patterns=['*.json','merges.txt','model.safetensors'])
    main(args.split,args.model_folder)
