# Reproducing the December 11 validation pilot

Run in a fresh clone so previously saved predictions and weights are preserved. The included CSVs, raw predictions and figure can be inspected without installing the model.

## Source and data

The evidence branch at `eada65d20a488577def421ba0cd399fa6abd7d17` contains the sentence manifest, 17-feature scorers, archived 32-pass outputs and training parquet files. The December adaptive decoder and trainer come from `37aec2cba3bcb56fa8ddb34ef5aa94b894f8f911`. The frozen 170M MDLM weights have SHA-256 `47149e73f7552f39ea9776dbe74d925d25237bcf2ed2e2ec03cdff9d51c82aa4`. Follow the branch's `data/milestone1/reproduce.txt` for the environment and patched model setup. Tested on Apple Silicon with PyTorch 2.15.0, Transformers 5.24.0 and datasets 5.2.0. The historical multiple-span notebook used CUDA.

With the environment and model set up, unpack the supplied ZIP at the repository root. It contains the scripts, checkpoints generated on December 11 and output files under `data/final_pass_pilot/`. The following commands overwrite the extracted working copies of the December results. Keep the original ZIP for comparison.

```sh
git checkout --detach eada65d20a488577def421ba0cd399fa6abd7d17
unzip /path/to/final_pass_pilot.zip
repo_dir="$PWD"
pilot_dir="$repo_dir/data/final_pass_pilot"
.venv/bin/python -c "from datasets import load_dataset; load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', revision='b08601e04326c79dfdd32d625aee71d232d685c3', split='validation')"
.venv/bin/python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('gpt2')"
HF_HUB_OFFLINE=1 PYTHONPATH="$repo_dir" .venv/bin/python -u "$pilot_dir/run.py" > "$pilot_dir/run.log" 2>&1
(
  set -e
  cd "$pilot_dir/adaptive"
  ln -s ../../milestone1/matched/run/data data
  ln -s ../../../mdlm-local mdlm-local
  for f in features.py sanity_check.py train_policies.py; do
    git show "37aec2cba3bcb56fa8ddb34ef5aa94b894f8f911:$f" | cmp - "code/$f"
  done
  HF_HUB_OFFLINE=1 "$repo_dir/.venv/bin/python" -u code/train_policies.py > train.log 2>&1
  HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/code" "$repo_dir/.venv/bin/python" -u run.py > run.log 2>&1
)
.venv/bin/python "$pilot_dir/summarize.py"
uv run --no-project --python .venv/bin/python --with matplotlib==3.11.2 python "$pilot_dir/plot.py"
```

## What each run measures

- Every method gets the same 256-token input window and one whole missing interior sentence. Sampling seed 53 produced 48 sentences from 17 validation articles, totaling 1,991 GPT-2 tokens (32–61 per sentence). Both scripts read the pinned validation split, verify its token-stream SHA-256, and check every reference and one-shot prediction against the saved archive. No test token cache is used.
- The first run reuses the sentence-trained 17-feature logistic regression and two-layer, 64-unit MLP. Their training used 32-pass rollouts. We vary the decoding budget, passing the actual budget to the milestone step-fraction feature. One-shot and 32-pass predictions were archived. We newly ran 2, 4 and 8. One-shot was also reproduced token-for-token. Each window receives exactly the stated number of nonempty model passes. The first pass can be reused since all methods start from identical masks.
- The second run trains the December 16-feature scorers using the existing sentence-specific rows. There are 80,236 training rows from 64 training sentences and 19,466 tuning rows from 16 separate validation sentences. Tuning articles are disjoint from the 48 evaluation sentences' articles. Training seed is 0 and MLP width is 64. The 16 input columns are selected by name. The only omitted milestone feature is the fraction of planned passes elapsed. The target is whether the base model’s current top guess matches the original token at that position.
- The December harness uses the unmodified decoding functions from the specified commit. It replaces the script's multi-span test input with the validated sentence manifest. All three policies, including logistic regression, run the same fixed 8-pass schedule, the same expected-mistakes budget of 6 per pass, and the same probability threshold of 0.5. The budget of 6 was chosen as one validation probe for multi-token commits on approximately 40-token gaps. Each adaptive pass commits at least one guess. Passes are counted for each unfinished passage until its gap is full. A shared adaptive parameter can give different pass counts for different scorers.
- `results.csv` gives counts, token-weighted exact accuracy, mean/median/90th-percentile active passes, and adjacent identical-token pairs strictly inside the missing sentence. Repetition is pooled over 1,943 within-gap neighboring pairs. It measures one specific failure and leaves other aspects of fluency unmeasured.
- `paired_differences.csv` uses 10,000 paired bootstrap samples of the 17 articles (seed 53). Differences for adaptive configurations compare the same stopping parameter. Their realized pass counts may differ. Intervals describe this validation sample and do not account for training-seed or model-selection uncertainty.
