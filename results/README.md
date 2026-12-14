# Final results: whole-sentence infilling

Produced by `final_run.py` on Modal (A100), Dec 13-14, 2026 (`modal run --detach modal_app.py --steps final`).

**Setup**
- Frozen MDLM-OWT (170M), WikiText-2. Each passage is a 256-token window inside one article with one whole
  middle sentence (15-64 tokens) masked; context visible on both sides.
- Splits: 600 train passages (training rows), 100 validation (checkpoint selection), 400 test (evaluation:
  12,049 masked tokens, 58 articles).
- Training rows: confidence- and random-order decoding at 4/8/16/32 passes (1.06M train rows).
- Scorers: logistic regression and an MLP (16 -> 64 -> 64 -> 1), 3 seeds, on 16 per-position features;
  label = is the model's current guess the true token.
- Methods at 4/8/16/32 passes: confidence, confidence + count rule, confidence + neighbor rule, lr,
  lr + count rule, mlp, mlp + count rule, oracle; plus one-shot (1 pass).
  - count rule: each pass, commit tokens used fewer times so far in the sentence first (score breaks ties).
  - neighbor rule: push down guesses that repeat a neighbor or a nearby known word.

**Metrics** (missing sentence only)
- exact match %; BERTScore F1 (RoBERTa-large, rescaled: 0 is roughly unrelated sentences); ROUGE-L F1;
  % of sentences containing a repeated 3-word phrase; % of tokens repeating the previous token.
- Paired comparisons: 95% intervals from resampling articles (2,000 draws).

**Files**
- `tables.txt`       full printed output: data sizes, validation AUROC, all tables, all comparisons
- `summary.csv`      one row per method x pass count (MLP = mean over seeds, plus seed std)
- `comparisons.csv`  paired differences with 95% intervals
- `examples.txt`     real fills side by side (8 passes) for qualitative examples
