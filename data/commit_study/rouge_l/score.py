"""Supplementary, paired ROUGE-L F1 analysis on the saved WikiText-2 test fills.

Reproduce from the repo root with
uv run --no-project --python 3.12 --with rouge-score==0.1.2 --with numpy==2.5.4 python data/commit_study/rouge_l/score.py
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from rouge_score import rouge_scorer

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
TEST = ROOT / "test"
SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
RANKERS = ("confidence", "lr", "mlp")


def write(name, rows):
    with (OUT/name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load_predictions(method, refs):
    folder = ROOT/"exploratory" if method == "lr_counts" else TEST
    predictions = json.loads((folder/f"{method}.json").read_text())
    passes = 1 if method == "one_shot" else 8
    hits = 0
    for r, p in zip(refs, predictions, strict=True):
        assert r["window_start"] == p["window_start"]
        assert len(p["fill_ids"]) == len(r["reference_ids"]) == len(p["commit_steps"]) == r["gap_length"]
        hits += sum(x == y for x, y in zip(r["reference_ids"], p["fill_ids"], strict=True))
        left = r["gap_length"]
        for step in range(1, passes+1):
            quota = -(-left//(passes+1-step))
            assert p["commit_steps"].count(step) == quota > 0
            left -= quota
        assert left == 0
    with (folder/"results.csv").open() as file:
        recorded = next(r for r in csv.DictReader(file) if r["method"] == method)
    assert hits == int(recorded["hits"])
    return predictions, passes


def main():
    locked = json.loads((ROOT/"selection.json").read_text())
    raw = (TEST/"manifest.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == locked["manifest_sha256"]
    manifest = json.loads(raw)
    refs = manifest["rows"]
    assert manifest["split"] == "test" and len(refs) == len(set(r["window_start"] for r in refs)) == 128
    assert sum(r["gap_length"] for r in refs) == 5076
    articles, group = np.unique([r["article"] for r in refs], return_inverse=True)
    assert len(articles) == 56
    methods = ["one_shot", *locked["test_methods"], "lr_counts"]
    summary, details, scores = [], [], {}
    for method in methods:
        predictions, passes = load_predictions(method, refs)
        values = []
        for r, p in zip(refs, predictions, strict=True):
            s = SCORER.score(r["sentence"], p["fill"])["rougeL"]
            values.append(s.fmeasure*100)
            details.append(dict(method=method, article=r["article"], window_start=r["window_start"],
                                precision=s.precision, recall=s.recall, rougeL_F1_100=s.fmeasure*100))
        scores[method] = np.array(values)
        summary.append(dict(method=method, passes=passes, sentences=len(refs), mean_rougeL_F1_100=np.mean(values)))
    write("scores.csv", sorted(summary, key=lambda r: -r["mean_rougeL_F1_100"]))
    write("per_sentence.csv", details)

    # Pair each generated gap with its own reference. Resample articles with
    # replacement and keep all systems together within each sampled article.
    draws = np.random.default_rng(53).integers(len(articles), size=(10000, len(articles)))
    sizes = np.bincount(group)[draws].sum(axis=1)
    def contrast(a, b):
        delta = scores[a] - scores[b]
        boot = np.bincount(group, weights=delta)[draws].sum(axis=1)/sizes
        lo, hi = np.quantile(boot, [.025, .975])
        return dict(change=delta.mean(), low95=lo, high95=hi, higher=int(sum(delta>1e-10)),
                    tied=int(sum(abs(delta)<=1e-10)), lower=int(sum(delta < -1e-10)))
    pairs = []
    for ranker in RANKERS:
        a, b = ranker+"_counts", ranker+"_plain"
        pairs.append(dict(ranker=ranker, without_rule=scores[b].mean(), with_rule=scores[a].mean(),
                          **contrast(a,b)))
    write("with_vs_without.csv", pairs)
    comparisons = [("mlp_counts","lr_counts"), ("mlp_counts","confidence_counts"),
                   ("lr_counts","confidence_counts"), ("mlp_counts","confidence_plain"),
                   ("lr_counts","confidence_plain")]
    write("between_methods.csv", [dict(method=a,baseline=b,**contrast(a,b)) for a,b in comparisons])
    print("Verified 128 aligned test windows, 56 articles, 5,076 masked tokens and pass schedules for all nine methods.")


if __name__ == "__main__":
    main()
