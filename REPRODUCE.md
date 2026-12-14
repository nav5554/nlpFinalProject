# Reproducing the whole-sentence study

The commands below start at the root of a clone of this branch. The current evidence is already unpacked. The archives under [archives/](archives/) support the original stand-alone replay instructions. Keep experimental reruns separate from the saved measurements. The original model passes were on Apple Silicon using PyTorch MPS and FP32. The earlier notebook used a different setup.

## Audit the published measurements without downloading MDLM

With Python 3.10 or newer, the first command needs only the standard library. It checks 3,200 outputs, quotas, alignment, token recovery, phrase repetition, ROUGE-L and BERTScore aggregation. It does not run the BERTScore encoder. To repeat the other analyses use uv and Python 3.12 from the repo root.

~~~sh
python3 data/commit_study/budgets/audit.py
uv run --no-project --python 3.12 --with numpy==2.5.4 python data/commit_study/check.py
uv run --no-project --python 3.12 --with numpy==2.5.4 python data/ta_review/paired_checks.py
python3 report/analysis/diagnose.py
uv run --no-project --python 3.12 --with matplotlib==3.11.2 python report/analysis/figures_report.py
~~~

The primary check regenerates test/word_check.json from archived outputs. The last command writes chart PDFs and score rows under tmp/pdfs/paper/. The table rows in main.tex are inlined. The paper can be built from the report directory using Tectonic.

~~~sh
cd report
tectonic main.tex
~~~

## Replay all 24 settings from the saved rankers and test manifest

Start in a **fresh clone**. The separate backup below keeps the original predictions. The scoring and analysis scripts write CSVs inside that clone. The tuned checkpoints in data/commit_study are small. The frozen MDLM and DistilRoBERTa weights are fetched separately from their pinned revisions. The BERTScore step downloads the encoder unless it is cached. PyTorch and Transformers versions below match the archived runs.

~~~sh
git clone --branch codex/final-project-handoff https://github.com/nav5554/nlpFinalProject.git nlp-replay
cd nlp-replay
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt torch==2.15.0 transformers==5.24.0 datasets==5.2.0 einops==0.8.2 omegaconf==2.4.0 bert-score==0.3.13 rouge-score==0.1.2 numpy==2.5.4 matplotlib==3.11.2 nltk==3.10.4
.venv/bin/python -c "from huggingface_hub import hf_hub_download; hf_hub_download('kuleshov-group/mdlm-no_flashattn-fp32-owt','model.safetensors',local_dir='mdlm-local',revision='60054720485e8aa080d5d2f3eaebafe1b829afb9')"
.venv/bin/python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('gpt2',revision='607a30d783dfa663caf39e06633721c8d4cfcd7e')"
work=data/commit_study/budgets
mv "$work/predictions" "$work/original_predictions"
.venv/bin/python -u "$work/decode.py"
.venv/bin/python -u "$work/score.py"
.venv/bin/python "$work/analyze.py"
.venv/bin/python "$work/audit.py"
.venv/bin/python "$work/figures.py"
~~~

The runner resumes files that exist in predictions. It verifies all starting guesses against one-shot and demands exact eight-pass agreement including commitment steps with the original full-readout runs. Device and numerical differences can cause those checks to fail. The optimized runner projects only the central 64 positions into the vocabulary after all transformer layers. The eight-pass check covers all six ranker/rule combinations.

## Refit the small rankers from the saved rows

For this optional replay, use the environment above and a new temporary directory. The parquet files contain the original milestone rows. The December code selects the 16 inputs by name. No model download is needed for this training step.

~~~sh
repo_dir="$PWD"
train_dir="$(mktemp -d)"
ln -s "$repo_dir/data/milestone1/matched/run/data" "$train_dir/data"
(cd "$train_dir" && "$repo_dir/.venv/bin/python" "$repo_dir/data/final_pass_pilot/adaptive/code/train_policies.py")
echo "$train_dir/policies"
~~~

Keep freshly trained weights separate from the frozen evidence. The archived prediction signatures include the exact checkpoint bytes.

## Earlier experiments

- The [original notebook and mask settings](data/milestone1/results-overview.txt) and [17-feature code](https://github.com/nav5554/nlpFinalProject/tree/eada65d20a488577def421ba0cd399fa6abd7d17) document the early work. Check out that specific commit in a separate clone to repeat scripts that import the older top-level features.
- The [December 16-feature update](https://github.com/nav5554/nlpFinalProject/tree/37aec2cba3bcb56fa8ddb34ef5aa94b894f8f911) is included at the branch root. The [adaptive pilot](data/final_pass_pilot/REPRODUCE.md), [adjacency controls](data/final_pass_pilot/deferral/REPRODUCE.md), [eight-pass study](data/commit_study/REPRODUCE.md) and [budget study](data/commit_study/budgets/REPRODUCE.md) retain their separate replay notes.
- To follow those historical instructions, first copy the matching ZIP from archives/ to a working directory outside your checkout. The archive scripts assume an earlier checkout and some will overwrite outputs. Local machine paths in new logs have been replaced with placeholders. The model weights, package caches and private submission links are excluded.
