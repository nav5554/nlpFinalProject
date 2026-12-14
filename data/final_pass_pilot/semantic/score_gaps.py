"""Score saved WikiText-2 missing sentences. Run from the evidence checkout."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from bert_score import BERTScorer
from transformers import AutoTokenizer

OUT = Path(__file__).resolve().parent
PILOT = OUT.parent
MODEL = "distilbert/distilroberta-base"
REVISION = "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b"


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def fills_for(setting, records):
    policy = setting["policy"]
    mode, value = setting["setting"].split()
    if setting["version"] == "milestone" and value in {"1", "32"}:
        return [r["fill_ids"][policy] for r in records]
    if setting["version"] == "milestone":
        path = PILOT / f"{policy}_{value}.json"
    else:
        path = PILOT / "adaptive" / f"{policy}_{mode}_{value}.json"
    saved = json.loads(path.read_text())
    assert set(saved) == {str(r["window_start"]) for r in records}
    fills = [saved[str(r["window_start"])] for r in records]
    return [v["fill_ids"] for v in fills] if setting["version"] == "december" else fills


def run(model_path):
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    records = json.loads((PILOT.parent / "milestone1/matched/predictions.json").read_text())
    refs = [tokenizer.decode(r["reference_ids"]).strip() for r in records]
    assert refs == [r["sentence"].strip() for r in records]
    assert len(refs) == 48 and sum(r["gap_length"] for r in records) == 1991
    scorer = BERTScorer(model_type=str(model_path), num_layers=5, idf=False,
                        rescale_with_baseline=False, use_fast_tokenizer=True, device="cpu",
                        batch_size=24)

    settings = list(csv.DictReader((PILOT / "results.csv").open()))
    per_sentence, summaries, score_vectors = [], [], {}
    for setting in settings:
        group = (setting["version"], setting["setting"], setting["policy"])
        fills = fills_for(setting, records)
        assert all(len(f) == r["gap_length"] for f,r in zip(fills, records, strict=True))
        texts = [tokenizer.decode(ids).strip() for ids in fills]
        hits = [sum(a == b for a,b in zip(ids,r["reference_ids"],strict=True))
                for ids,r in zip(fills,records,strict=True)]
        assert sum(hits) == int(setting["hits"])
        scores = scorer.score(texts, refs, batch_size=24)[2].numpy()
        assert np.isfinite(scores).all()
        score_vectors[group] = scores
        header = dict(zip(("version","setting","policy"),group,strict=True))
        summaries.append(dict(**header, mean_passes=setting["mean_passes"],
                              exact_pct=setting["accuracy_pct"], repetition_pct=setting["repetition_pct"],
                              mean_raw_bertscore_f1=float(scores.mean())))
        for r,ref,fill,hit,score in zip(records,refs,texts,hits,scores,strict=True):
            per_sentence.append(dict(**header, article=r["article"], window_start=r["window_start"],
                                     gap_length=r["gap_length"], exact_hits=hit, raw_bertscore_f1=float(score),
                                     reference=ref, fill=fill))
        print(*group, round(float(scores.mean()),5),flush=True)

    articles = np.array([r["article"] for r in records])
    ids, groups = np.unique(articles,return_inverse=True)
    sampled = np.random.default_rng(53).integers(len(ids),size=(10000,len(ids)))
    denominator = np.bincount(groups)[sampled].sum(axis=1)
    differences = []
    for (version,setting,policy),vec in score_vectors.items():
        if policy != "mlp":
            continue
        for baseline in ("confidence","lr","one_shot"):
            key = ("milestone","fixed 1",baseline) if baseline=="one_shot" else (version,setting,baseline)
            delta = vec - score_vectors[key]
            boots = np.bincount(groups,weights=delta)[sampled].sum(axis=1)/denominator
            lo,hi = np.quantile(boots,[.025,.975])
            differences.append(dict(version=version,setting=setting,compared_to=baseline,
                                    diff=float(delta.mean()),low95=float(lo),high95=float(hi)))
    write_csv("results.csv",summaries)
    write_csv("per_sentence.csv",per_sentence)
    write_csv("differences.csv",differences)
    original = refs[0]
    assert "south-southeast" in original
    controls = {"exact copy": original,
                "hand-written paraphrase": "When it was declared, the depression lay roughly 335 miles (540 km) south-southeast of Lázaro Cárdenas, Mexico.",
                "wrong direction": original.replace("south-southeast","north-northwest"),
                "different article": next(ref for r,ref in zip(records,refs) if r["article"] != records[0]["article"])}
    f1 = scorer.score(list(controls.values()),[original]*len(controls))[2].tolist()
    assert abs(f1[0]-1.0)<1e-5
    checks = [dict(control=label,reference=original,comparison=pair,raw_f1=score)
              for (label,pair),score in zip(controls.items(),f1,strict=True)]
    write_csv("metric_checks.csv", checks)
    for row in checks:
        print(row["control"],round(row["raw_f1"],5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-folder", type=Path)
    args = parser.parse_args()
    if args.model_folder is None:
        from huggingface_hub import snapshot_download
        path = snapshot_download(MODEL,revision=REVISION,allow_patterns=[
            "config.json","merges.txt","vocab.json","tokenizer.json","tokenizer_config.json","model.safetensors"])
    else:
        path = args.model_folder
    run(path)
