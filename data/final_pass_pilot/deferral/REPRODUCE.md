# Reproduction

The ZIP contains the December 16-feature scorer checkpoints, code snapshots, fixed-eight baseline predictions, semantic baseline results and this new validation experiment. Extract the ZIP at the root of a fresh evidence checkout, commit eada65d20a488577def421ba0cd399fa6abd7d17. Use the model setup in data/milestone1/reproduce.txt. The archive assumes the 170M model files in mdlm-local and the original data/milestone1/matched/predictions.json from that branch. The December decoder and training code come from commit 37aec2cba3bcb56fa8ddb34ef5aa94b894f8f911.

The original sampling seed is 53, training seed 0. The sentence-trained checkpoints were fit using 32-pass trajectories. Generation here uses eight rounds and at each round takes the ceiling of remaining blanks divided by remaining rounds. The manifest contains 48 interior sentence gaps of 32–61 tokens across 17 validation articles. Model runs used MPS on Apple Silicon and the semantic evaluator used CPU. Baseline predictions were verified token for token before analyzing changes. All methods use the same reference IDs, masks, model and quotas. Each output JSON includes the pass on which each token was fixed.

Run from the project root in the prepared Python environment. The script will verify the validation token digest against the previous archive. Use the model and tokenizer caches or allow the pinned downloads. Scoring uses bert-score 0.3.13, layer 5 of DistilRoBERTa-base, fast tokenizer, raw scores without IDF, restricted to the generated gap.

```sh
.venv/bin/python -m pip install bert-score==0.3.13 matplotlib
pilot=data/final_pass_pilot
PYTHONPATH="$PWD/$pilot/adaptive/code" .venv/bin/python "$pilot/deferral/pilot.py"
.venv/bin/python "$pilot/deferral/analyze.py"
.venv/bin/python "$pilot/deferral/shuffle.py"
.venv/bin/python "$pilot/deferral/figure.py"
```

The original environment used PyTorch 2.15.0 and Transformers 5.24.0. With a uv-managed environment use uv pip install --python .venv/bin/python for the packages. The file shuffle.py needs only NumPy, existing JSON predictions and the original archive. To reproduce the December training from the evidence checkout, create an adaptive/data symlink to ../../milestone1/matched/run/data inside data/final_pass_pilot/adaptive and run code/train_policies.py from that adaptive directory in a fresh copy. Pretrained scorer files are included.

Results aggregate exact matches over 1,991 masked positions and adjacent repetition over 1,943 within-gap pairs. Repeated trigrams count each occurrence beyond the first within each fill, divided by 1,895 within-gap trigrams. Hits inside runs count exact matches adjacent to at least one identical generated token. Same-round and cross-round repetitions partition identical pairs by their commitment steps. BERTScore averages equally over sentences. Differences use 10,000 paired resamples of articles, seed 53. Intervals are exploratory and do not cover checkpoint or experiment selection. No held-out test result is included.
