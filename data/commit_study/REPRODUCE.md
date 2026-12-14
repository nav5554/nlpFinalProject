# Reproducing the eight-pass sentence experiment

The archive includes the locked selection, sample manifests, per-token predictions and pass numbers, the December 16-feature scorers, and the evaluation scripts. For a quick audit, extract it to any folder and run the following from the extraction directory with Python and NumPy installed.

```sh
python3 data/commit_study/check.py
```

The audit verifies the locked files, the reconstructed historical exclusions, passage identifiers, all three-token repeat counts and every exact-match total. It also computes a supplementary word-level check that removes punctuation and ignores case. The BERTScore calculation requires the encoder specified below.

## Replay from the frozen study

Use a fresh checkout to keep all saved measurements available for comparison. Start in the directory containing the ZIP. The commands assume a Unix shell with uv installed. Retain the full archive as the reference copy. The replay copies only the code, model checkpoints, selection, test manifest and validation summary into an empty run directory. Run the commands from the repository root after cloning.

```sh
git clone https://github.com/nav5554/nlpFinalProject.git
cd nlpFinalProject
git checkout --detach eada65d20a488577def421ba0cd399fa6abd7d17
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt torch==2.15.0 transformers==5.24.0 datasets==5.2.0 bert-score==0.3.13 nltk==3.10.4 matplotlib==3.11.2
.venv/bin/python -c "from huggingface_hub import hf_hub_download; hf_hub_download('kuleshov-group/mdlm-no_flashattn-fp32-owt','model.safetensors',local_dir='mdlm-local',revision='60054720485e8aa080d5d2f3eaebafe1b829afb9')"
.venv/bin/python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('gpt2')"
unzip ../commit_study.zip -d replay_inputs
study=data/commit_study
saved=replay_inputs/data/commit_study
mkdir -p "$study/test" "$study/validation"
cp "$saved"/*.py "$saved"/*.pt "$saved"/protocol.txt "$saved"/selection.json "$study/"
cp "$saved"/test/manifest.json "$study/test/"
cp "$saved"/validation/results.csv "$study/validation/"
.venv/bin/python "$study/run.py" test
.venv/bin/python "$study/evaluate.py" test
.venv/bin/python "$study/check.py"
.venv/bin/python "$study/figure.py"
.venv/bin/python "$study/examples.py"
```

The runner resumes at the first missing method. Use a fresh output directory for any changed configuration. The experiment was run on Apple Silicon with MPS model inference, 8-window forward batches and CPU DistilRoBERTa scoring. Other hardware and library versions can change tie breaking or floating-point outputs. The model checksum is 47149e73f7552f39ea9776dbe74d925d25237bcf2ed2e2ec03cdff9d51c82aa4.

## Data and selection

The WikiText-2 raw revision is b08601e04326c79dfdd32d625aee71d232d685c3. Each sample is a complete interior sentence identified by English Punkt with context on both sides. The true gap length is provided. Each 256-token window lies inside one article. The sample code reads the official test split directly and checks any existing cleaned test cache against the reconstructed token IDs. To regenerate the manifest from scratch in a fresh run, use the commands below before decoding.

```sh
.venv/bin/python -m nltk.downloader punkt_tab
.venv/bin/python data/commit_study/sample.py
```

The validation set is the same 48 sentences in 17 validation articles used in the earlier local experiment, seed 53. The development file records the candidate rules and the test selection is in selection.json. To repeat development in a separate fresh evidence checkout, copy the archive's data/final_pass_pilot/deferral files to that checkout along with the study Python scripts, two checkpoints and protocol.txt. Generate the test manifest with sample.py and then run the validation commands. The validation runner checks reproduced baseline token IDs against the saved December experiment. Use the same backend for this exact verification.

```sh
.venv/bin/python data/commit_study/run.py validation
.venv/bin/python data/commit_study/evaluate.py validation
```

The evidence branch contains the original sentence training rows. features.py and the training script come from commit 37aec2cba3bcb56fa8ddb34ef5aa94b894f8f911. The included policies use 64 training sentences and 16 tuning sentences, 32-pass training trajectories and training seed 0. All learned policies used those checkpoints unchanged at eight evaluation passes. To regenerate them in an isolated directory, run the following from the evidence checkout.

```sh
repo_dir="$PWD"
mkdir -p data/retrain_commit_study
git show 37aec2cba3bcb56fa8ddb34ef5aa94b894f8f911:train_policies.py > data/retrain_commit_study/train_policies.py
cp data/commit_study/features.py data/retrain_commit_study/
(
  cd data/retrain_commit_study
  ln -s ../milestone1/matched/run/data data
  "$repo_dir/.venv/bin/python" train_policies.py
)
```

## How to read the outputs

- In results.csv, repeat3_pct counts all occurrences after the first of each three-token sequence in each generated gap, pooled over all within-gap triples. Adjacent repetition counts consecutive identical IDs. Both use GPT-2 tokens, including punctuation. The word-level sensitivity check is supplementary.
- Exact recovery is position-aligned token matches divided by all original masked positions. BERTScore is mean raw F1 over sentences using DistilRoBERTa-base revision fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b, layer 5, fast tokenizer, no IDF or baseline rescaling. Only the generated gap and its reference are scored. A high score does not guarantee factual agreement.
- Differences.csv reports the first method minus the baseline. Rates use percentage points and BERTScore uses raw F1. Each interval resamples whole articles 10,000 times with seed 53 while keeping the systems paired. One training seed limits claims about optimization variability.
- The earlier corpus exploration used the WikiText-2 test split. Selection excludes overlaps with the documented 40- and 300-window draws, which share a seed. Other passages from some of the same articles appeared in prior work. The scope of the new evidence is fresh windows for this task.

## Additional checks after the primary analysis

After reproducing the eight-pass test, run the following from the same checkout. The first command repeats the post-hoc logistic regression control and scores it against the same passages. The second uses saved token IDs only and prints how many correct predictions came from each of the two most diagnostic token types. The CSV includes all reference token types so the breakdown can be inspected directly.

```sh
.venv/bin/python data/commit_study/linear_control.py
.venv/bin/python data/commit_study/hits.py
```

The extra logistic run is stored under exploratory/. It does not modify the locked comparison. For fully offline auditing from the extracted archive, run hits.py alone after check.py. The original training log is included under data/final_pass_pilot/adaptive/.

## Optional reading exercise

Run `.venv/bin/python data/commit_study/blind.py` after the main experiment to regenerate reading.md and its separate key. This samples 24 different articles uniformly without replacement and one passage per article (seed 4706). The validation-selected rule and confidence-first each appear on the left in 12 pairs. Each team member can independently record judgments before viewing reading_key.csv. Report wins, ties, neither, losses and agreement on each criterion. This exploratory sheet has no human ratings yet.
