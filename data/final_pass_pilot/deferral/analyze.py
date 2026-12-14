"""Aggregate the pilot by method and bootstrap paired changes by article."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from bert_score import BERTScorer

OUT = Path(__file__).resolve().parent
ARCHIVE = OUT.parents[1] / "milestone1/matched"
POLICIES = ("confidence", "lr", "mlp")
RULES = ("plain", "duplicate", "spacing")


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def evaluate(row, sample, f1):
    pred = np.array(sample["fill_ids"])
    gold = np.array(row["reference_ids"])
    steps = np.array(sample["commit_steps"])
    assert len(pred) == len(gold) == len(steps)
    assert row["window_start"] == sample["window_start"] and row["article"] == sample["article"]
    left = len(pred)
    for step in range(1,9):
        quota = -(-left//(9-step))
        assert (steps==step).sum() == quota
        left -= quota
    assert left == 0
    repeats = pred[1:] == pred[:-1]
    same_round = steps[1:] == steps[:-1]
    repeated_token = np.r_[False, repeats] | np.r_[repeats, False]
    hits = pred == gold
    trigrams = list(zip(pred, pred[1:], pred[2:]))
    return dict(tokens=len(gold), pairs=len(repeats), hits=int(hits.sum()),
                trigrams=len(trigrams), repeated_trigrams=len(trigrams)-len(set(trigrams)),
                hits_in_runs=int((hits & repeated_token).sum()),
                hits_outside_runs=int((hits & ~repeated_token).sum()),
                same_round_repeats=int((repeats & same_round).sum()),
                cross_round_repeats=int((repeats & ~same_round).sum()),
                repeats=int(repeats.sum()), raw_f1=float(f1))


def main(model_path):
    torch.set_num_threads(4)
    rows = json.loads((ARCHIVE / "predictions.json").read_text())
    refs = [r["sentence"].strip() for r in rows]
    assert len(rows) == 48 and sum(r["gap_length"] for r in rows) == 1991
    model = BERTScorer(model_type=str(model_path),num_layers=5,device="cpu",batch_size=24,
                       use_fast_tokenizer=True,rescale_with_baseline=False,idf=False)
    original = list(csv.DictReader((OUT.parent / "semantic/results.csv").open()))
    by_method, details, summary = {}, [], []
    for policy in POLICIES:
        for rule in RULES:
            samples = json.loads((OUT / f"{policy}_{rule}.json").read_text())
            fills = [s["fill"] for s in samples]
            scores = model.score(fills,refs,batch_size=24)[2].numpy()
            if rule == "plain":
                base = next(r for r in original if r["version"] == "december"
                            and r["setting"] == "fixed 8" and r["policy"] == policy)
                assert abs(scores.mean()-float(base["mean_raw_bertscore_f1"])) < 0.00001
            stats = [evaluate(r,s,f) for r,s,f in zip(rows,samples,scores,strict=True)]
            by_method[policy,rule] = stats
            for r,s,counts in zip(rows,samples,stats,strict=True):
                details.append(dict(policy=policy,rule=rule,window_start=r["window_start"],
                                    article=r["article"],**counts,reference=r["sentence"],fill=s["fill"]))
            totals = {k:sum(s[k] for s in stats) for k in stats[0] if k!="raw_f1"}
            summary.append(dict(policy=policy,rule=rule,passes=8,**totals,
                                exact_pct=100*totals["hits"]/totals["tokens"],
                                repeat_pct=100*totals["repeats"]/totals["pairs"],
                                repeated_trigram_pct=100*totals["repeated_trigrams"]/totals["trigrams"],
                                mean_raw_f1=float(scores.mean())))
            print(policy,rule,totals["hits"],totals["repeats"],round(float(scores.mean()),4),flush=True)
    write_csv("results.csv",summary)
    write_csv("sentences.csv",details)
    articles,groups = np.unique([r["article"] for r in rows],return_inverse=True)
    assert len(articles)==17
    draw = np.random.default_rng(53).integers(len(articles),size=(10000,len(articles)))
    def resample(values):
        return np.bincount(groups,weights=values)[draw].sum(axis=1)
    metrics = {"hits": "tokens","repeats":"pairs","raw_f1":None,"hits_outside_runs":"tokens","repeated_trigrams":"trigrams"}
    contrasts = []
    for p in POLICIES:
        for ref in [(p,"plain"), (p,"spacing"), ("confidence","plain"),("confidence","duplicate"),("lr","duplicate")]:
            if ref==(p,"duplicate") or (p,ref) in contrasts:
                continue
            contrasts.append((p,ref))
    changes = []
    for p,ref in contrasts:
        chosen = by_method[p,"duplicate"]
        comparison = by_method[ref]
        for metric,denom in metrics.items():
            delta = np.array([a[metric]-b[metric] for a,b in zip(chosen,comparison,strict=True)])
            count = np.array([s[denom] if denom else 1 for s in chosen])
            factor = 100 if denom else 1
            boot = factor*resample(delta)/resample(count)
            low,high = np.quantile(boot,[.025,.975])
            changes.append(dict(method=p+"_duplicate",baseline="_".join(ref),metric=metric,
                                change=factor*delta.sum()/count.sum(),low95=low,high95=high))
    write_csv("differences.csv",changes)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-folder",type=Path)
    args = parser.parse_args()
    if args.model_folder is None:
        from huggingface_hub import snapshot_download
        path = snapshot_download("distilbert/distilroberta-base",revision="fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b",
                                 allow_patterns=["*.json","merges.txt","model.safetensors"])
    else:
        path = args.model_folder
    main(path)
