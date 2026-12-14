# When to Remove the Mask

**Repetition and recovery in whole-sentence infilling** · COMS 4705 · Arnav Sehgal and Tobias Thurston

**[Start here, Arnav](HANDOFF.md)** · [Report PDF](report/COMS4705_Final_Report.pdf) · [LaTeX](report/main.tex) · [New introduction draft](report/introduction_draft.tex) · [All 24 comparisons](data/commit_study/budgets/comparison.pdf) · [Reproduce the results](REPRODUCE.md)

A frozen masked diffusion language model proposes a token for each blank. We ask whether a small neural network can recover more of a missing sentence by deciding which guesses to commit first, and how much of the apparent benefit comes from repeating common tokens.

At eight passes, the MLP recovered 90 more original tokens than confidence-first. Matches on commas and the token for lowercase “the” with a leading space increased by 97. On all other token IDs combined it lost seven. A simple rule that delays duplicate guesses reduced the share of repeated token trigrams for confidence-first from 17.26% to 4.63%, at a cost of 11 exact hits out of 5,076 masked tokens. With the rule, the MLP and confidence tied on exact recovery. The best ranker for avoiding repeated phrases depended on the budget.

## Check the saved results locally

No model download is needed for this check. Use Python 3.10 or newer.

```sh
git clone --branch codex/final-project-handoff https://github.com/nav5554/nlpFinalProject.git
cd nlpFinalProject
python3 data/commit_study/budgets/audit.py
```

Use the [matched test sample](data/commit_study/test/manifest.json) and [budget runner](data/commit_study/budgets/decode.py) for the paper. The root scripts come from the December update on main and default to an earlier masking experiment. The older 17-feature code is available at [the milestone commit](https://github.com/nav5554/nlpFinalProject/tree/eada65d20a488577def421ba0cd399fa6abd7d17).

## Where to find things

| Question | Files |
|---|---|
| What do we claim and what still needs review? | [Team handoff](HANDOFF.md), [report and editing notes](report/README.md) |
| How did the experiments evolve? | [Historical experiments](data/milestone1/results-overview.txt), [validation pilot](data/final_pass_pilot), [primary study](data/commit_study/FINDINGS.md) |
| What exactly does the rule do? | [select and decode](data/commit_study/run.py), [16 inputs](data/commit_study/features.py), [training log](data/final_pass_pilot/adaptive/train.log) |
| What did we select on validation? | [Protocol](data/commit_study/protocol.txt), [validation metrics](data/commit_study/validation/results.csv), [locked selection](data/commit_study/selection.json) |
| Where are the outputs? | [Generated text, IDs and commit steps](data/commit_study/budgets/predictions), [scores](data/commit_study/budgets/results.csv), [paired intervals](data/commit_study/budgets/contrasts.csv) |
| Can we audit the interpretation? | [Token counts](data/commit_study/budgets/hit_types.csv), [follow-up contrasts](data/ta_review/paired_checks.txt), [examples](data/commit_study/test/examples.json) |

![Four evaluation metrics across decoding budgets](data/commit_study/budgets/trends.png)

## Milestone 1

**Research question.** When a frozen masked diffusion language model fills in a
whole missing sentence, does using a small neural network to choose which token
guesses to commit first improve masked-token accuracy over confidence-first
decoding at the same number of decoding steps?

On 48 held-out WikiText-2 validation sentences from 17 articles, confidence-first
recovered 78 of 1,991 masked tokens. With the same frozen model, starting masks,
and 32 passes, the sentence-trained MLP with two 128-unit hidden layers recovered
104 (5.22% vs. 3.92%). The paired 95% article-bootstrap interval for the gain was
+0.61 to +2.09 percentage points. Logistic regression recovered 108 tokens, and
one-shot decoding recovered 173. This pilot used one training seed.

- [Editable milestone draft](data/milestone1/matched/NLP%20Milestone%201.docx)
- [Results across all masking settings](data/milestone1/results-overview.txt) and [historical notebook evidence](data/milestone1/historical-evidence.txt)
- [Sentence pilot results](data/milestone1/matched/results.json), [predictions](data/milestone1/matched/predictions.json), and [paired comparisons](data/milestone1/matched/audit.json)
- [Exact reproduction commands for the sentence pilot](data/milestone1/matched/reproduce.txt) and [base environment setup](data/milestone1/reproduce.txt)
- [Download the complete milestone evidence packet](data/milestone1/Milestone%201%20complete%20evidence.zip)

## Original environment and multi-span sanity check

Works on Apple Silicon (MPS), NVIDIA GPUs (CUDA, e.g. Colab/GCP), or CPU.

```bash
git clone --branch codex/final-project-handoff https://github.com/nav5554/nlpFinalProject.git
cd nlpFinalProject
python3 -m venv .venv && source .venv/bin/activate   # skip on Colab
pip install -r requirements.txt

# Download the model weights (680 MB) into mdlm-local/
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('kuleshov-group/mdlm-no_flashattn-fp32-owt', 'model.safetensors', local_dir='mdlm-local')"

# Check everything works
python setup.py          # one sentence, two masked words
python sanity_check.py   # WikiText-2: one-shot vs. confidence decoding
```

`sanity_check.py` downloads WikiText-2 on first run and caches the tokenized
test split in `data/`.

## Model

We use **MDLM-OWT** (~170M parameters, GPT-2 tokenizer, `[MASK]` id 50257),
kept frozen. `mdlm-local/` contains the model code from
[`kuleshov-group/mdlm-no_flashattn-fp32-owt`](https://huggingface.co/kuleshov-group/mdlm-no_flashattn-fp32-owt)
with these modifications so it runs without flash-attention (including on Macs):

- Replaced `flash_attn`'s rotary embedding with an equivalent pure-PyTorch version
  (`qkv * cos + rotate_half(qkv) * sin`) and removed the `flash_attn` imports.
- Removed TorchScript JIT fusion flags and `@torch.jit.script` decorators
  (unsupported on Apple MPS); inlined `modulate_fused` to preserve the original math.
- Added `self.post_init()` to `MDLM.__init__` for compatibility with transformers v5.

## Credits

MDLM: Sahoo et al., *Simple and Effective Masked Diffusion Language Models*,
NeurIPS 2024 ([code](https://github.com/kuleshov-group/mdlm), Apache-2.0).
