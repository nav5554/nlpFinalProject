# ROUGE-L on saved whole-sentence completions

This supplementary analysis uses the original WikiText-2 test sample of 128 missing sentences from 56 articles. Each iterative system used the same 5,076 masked token positions, eight passes and per-pass quotas. One-shot fills the whole sentence in one pass, so changing the order cannot change which positions it selects. Spacing out neighbors and deferring identical adjacent guesses were separate control policies. Only confidence, logistic regression and the MLP have matched runs with and without the full count rule.

For each sentence we compare only the generated gap with the original missing sentence using rouge-score 0.1.2, rougeL F1, the package's default lowercase alphanumeric tokenizer, and no stemming. This gives partial credit for words in the same order even when their positions differ. We average F1 over sentences and multiply by 100. It measures wording and order. It cannot establish factual fidelity or readability.

| Ranker | Without rule | With rule | Difference | Paired 95% interval for difference |
|---|---:|---:|---:|---:|
| Confidence-first | 17.60 | 18.49 | +0.89 | −0.10 to +1.96 |
| Logistic regression | 17.71 | 19.35 | +1.64 | +0.63 to +2.62 |
| MLP | 15.72 | 19.28 | +3.56 | +2.42 to +4.75 |

The MLP with the rule scored 1.68 points above unmodified confidence-first (95% interval +0.60 to +2.81). With the rule on both systems, the MLP scored 0.07 below logistic regression (−0.88 to +0.75). We cannot reliably distinguish the two learned rankers on this metric. Confidence plus counts was selected on validation in the original study. Logistic regression plus counts and this ROUGE-L evaluation were follow-up analyses. No training, generation or model selection used ROUGE-L.

All intervals resample 56 whole articles with replacement 10,000 times, seed 53, keeping the predictions for each sentence paired. They quantify sampling variation for these saved models. They exclude variation from different training seeds and are unadjusted for multiple comparisons. See scores.csv for all nine methods, with_vs_without.csv for within-ranker comparisons, between_methods.csv for the other contrasts and per_sentence.csv for individual scores.

## Reproduce

From the directory containing this file, run the following commands. Only the saved test inputs in the archive are needed.

```sh
uv run --no-project --python 3.12 --with rouge-score==0.1.2 --with numpy==2.5.4 python score.py
uv run --no-project --python 3.12 --with matplotlib==3.11.2 python plot.py
```
