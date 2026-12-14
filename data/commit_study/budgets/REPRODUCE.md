# Reproducing the 4, 8, 16 and 32 pass experiment

## Quick audit

From the directory where the results archive was extracted, run the following. The audit uses the Python standard library only. The subsequent commands rebuild paired intervals and figures using uv.

```sh
work=data/commit_study/budgets
python3 "$work/audit.py"
uv run --no-project --python 3.12 --with numpy==2.5.4 python "$work/analyze.py"
uv run --no-project --python 3.12 --with matplotlib==3.11.2 python "$work/figures.py"
```

The audit checks the original test manifest, all 3,200 predictions including the one-shot reference, article and window IDs, per-pass quotas, exact hits, repeated phrases and an independent ROUGE-L implementation. BERTScore means are checked against saved per-sentence values. Recomputing the BERTScore encoder output requires score.py.

## Full replay

The original checkout was on the codex/milestone-1-evidence branch at eada65d20a488577def421ba0cd399fa6abd7d17. The two rankers and features.py are from the December training run with the 16-feature code from 37aec2cba3bcb56fa8ddb34ef5aa94b894f8f911. They are included in the results archive. Keep the archive intact and replay in a new checkout. Start in the folder containing step_comparison.zip.

```sh
git clone https://github.com/nav5554/nlpFinalProject.git step-replay
cd step-replay
git checkout --detach eada65d20a488577def421ba0cd399fa6abd7d17
unzip ../step_comparison.zip
work=data/commit_study/budgets
mv "$work/predictions" "$work/original_predictions"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.15.0 transformers==5.24.0 datasets==5.2.0 einops==0.8.2 omegaconf==2.4.0 bert-score==0.3.13 rouge-score==0.1.2 numpy==2.5.4 matplotlib==3.11.2
.venv/bin/python -c "from huggingface_hub import hf_hub_download; hf_hub_download('kuleshov-group/mdlm-no_flashattn-fp32-owt','model.safetensors',local_dir='mdlm-local',revision='60054720485e8aa080d5d2f3eaebafe1b829afb9')"
.venv/bin/python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('gpt2',revision='607a30d783dfa663caf39e06633721c8d4cfcd7e')"
.venv/bin/python -u "$work/decode.py"
.venv/bin/python -u "$work/score.py"
.venv/bin/python "$work/analyze.py"
.venv/bin/python "$work/audit.py"
.venv/bin/python "$work/figures.py"
```

The runner resumes verified entries already in predictions. The saved study ran locally on Apple Silicon with MPS and FP32. The code stops on any discrepancy between eight-step generations and the archived eight-step run. Other hardware, package versions and tie-breaking can affect exact reproduction. For an offline audit on different hardware use the first set of commands.

All 256 positions go through all transformer layers. Only positions 96 through 159 can be missing, so the default runner applies the final vocabulary projection to those positions. Noncandidate positions never enter the ranker as blanks. Use --full-readout on decode.py in a separate replay to compute the unused vocabulary scores too. The saved predictions exactly matched all six previous eight-pass runs that used the full readout, including the commit step for each token. Within the study all methods reuse the first identical model output, which counts as pass 1.

## Methods

- One full interior sentence of known length (32–63 GPT-2 tokens) is masked per 256-token window. The 128 test passages cover 56 WikiText-2 articles and 5,076 masked tokens, sampling seed 4705. Each method uses the same mask and commits the ceiling of remaining blanks divided by remaining passes. Every pass is nonempty. Sampling and model details are pinned in the manifest and predictions/signature.json.
- Confidence ranks the MDLM's top guesses directly. Logistic regression and the MLP rank them using estimated correctness. The two scorers were trained once with seed 0 on 32-step confidence and random trajectories from 64 training sentences, with 16 validation sentences for checkpoint selection. We reused the frozen weights at every budget.
- The count rule gives priority to tokens with fewer previously committed copies in the gap, counting earlier proposals in the same ranked pass as well. Confidence, logistic regression or the MLP breaks ties. Only the positions chosen change. The language model always supplies the tokens.
- Exact recovery is the fraction of the 5,076 original hidden token IDs restored at their original positions. BERTScore is raw F1 averaged over sentences, DistilRoBERTa-base fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b, layer 5, fast tokenizer, no IDF or rescaling. ROUGE-L is the mean of sentence F1 values times 100, using rouge-score 0.1.2 with default tokenization, no stemming. Both score the gap alone.
- Repetition is the percentage of 128 generated sentences containing a three-word sequence more than once. Case is folded and punctuation is ignored. Overlapping repetitions count, and each sentence contributes at most one event. The supplementary token-trigram column in results.csv retains the earlier study's separate metric for comparison.
- Reported intervals use 10,000 paired bootstrap draws of the 56 articles (seed 53), keeping every sentence in the sampled articles and recomputing the metric denominators. In contrasts.csv the difference is the first method minus the comparison method. Intervals are descriptive and unadjusted for multiple comparisons.
- This is a follow-up using the same data as the initial eight-step study. The 128 windows avoid the 300 reconstructed historical windows, but 52 articles appeared in prior corpus exploration. No checkpoint was tuned in this comparison. The results reflect one training seed and one base model. Additional comparisons across budgets, including eight versus 32 passes, are exploratory.
