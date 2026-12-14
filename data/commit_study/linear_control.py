"""Post-hoc check of the count rule using the linear ranker on the same 128 windows."""
import argparse
import json
from pathlib import Path

import torch
from bert_score import BERTScorer
from transformers import AutoModelForMaskedLM, AutoTokenizer

from run import DEVICE, MASK, OUT, decode, load_scorer, make_batch, predict_full, save
from evaluate import count, paired, summarize, write_csv


@torch.inference_mode()
def control(folder):
    torch.manual_seed(0)
    tok=AutoTokenizer.from_pretrained('gpt2')
    test=OUT/'test'
    records,start,gaps=make_batch(tok,'test',test)
    model=AutoModelForMaskedLM.from_pretrained('./mdlm-local',trust_remote_code=True).to(DEVICE).eval()
    scorers={'lr':load_scorer(OUT/'lr.pt',DEVICE)}
    first=predict_full(model,start,MASK,8)
    initial=json.loads((test/'one_shot.json').read_text())
    assert all(first[1][i,gaps[i]].tolist()==r['fill_ids'] for i,r in enumerate(initial))
    filled,steps=decode(model,start,gaps,first,scorers,'lr_counts')
    results=[]
    for i,r in enumerate(records):
        f=filled[i,gaps[i]].tolist()
        step_ids=steps[i,gaps[i]].tolist()
        remaining=len(f)
        for k in range(1,9):
            quota=-(-remaining//(9-k))
            assert step_ids.count(k)==quota
            remaining-=quota
        results.append(dict(window_start=r['window_start'],fill_ids=f,
                            commit_steps=step_ids,fill=tok.decode(f).strip()))
    save(folder/'lr_counts.json',results)
    return records,results


def main(encoder):
    folder=OUT/'exploratory'
    folder.mkdir(exist_ok=True)
    records,results=control(folder)
    torch.set_num_threads(4)
    model=BERTScorer(model_type=str(encoder),num_layers=5,device='cpu',batch_size=24,
                     use_fast_tokenizer=True,rescale_with_baseline=False,idf=False)
    stats={}
    for method in ['lr_counts','mlp_counts','confidence_counts','confidence_plain']:
        preds=results if method=='lr_counts' else json.loads((OUT/'test'/f'{method}.json').read_text())
        scores=model.score([r['fill'] for r in preds],[r['sentence'] for r in records],batch_size=24)[2].tolist()
        stats[method]=[count(r['reference_ids'],p['fill_ids'],s) for r,p,s in zip(records,preds,scores,strict=True)]
    summary=[dict(method=m,**summarize(v)) for m,v in stats.items()]
    write_csv(folder/'results.csv',summary)
    write_csv(folder/'differences.csv',paired(stats,records,[('mlp_counts','lr_counts'),
        ('lr_counts','confidence_plain'),('lr_counts','confidence_counts')]))
    print(summary[0])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model-folder',type=Path)
    args=parser.parse_args()
    if args.model_folder is None:
        from huggingface_hub import snapshot_download
        args.model_folder=snapshot_download('distilbert/distilroberta-base',
            revision='fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b',
            allow_patterns=['*.json','merges.txt','model.safetensors'])
    main(args.model_folder)
