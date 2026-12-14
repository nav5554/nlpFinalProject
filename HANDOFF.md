# Arnav's handoff · December 13, 2026

**Start with the [full paper draft](report/COMS4705_Final_Report.pdf) and [updated opening](report/introduction_draft.tex).** The paper is the complete version from before the paragraph-by-paragraph revision. The newer introduction lives separately so we can compare versions. The next writing step is to connect the misleading accuracy gain to the count rule in paragraph four.

## What are we trying to show?

When a frozen masked diffusion language model reconstructs a whole missing sentence, can a learned policy recover more of the original tokens than confidence-first at the same number of model passes? How much of the observed gain is explained by repetitive predictions?

We care about the quality of parallel text generation. Filling several blanks at once can save model calls, but each decision becomes permanent before those guesses can inform one another. A few individually likely guesses can form a poor sentence together. The main comparison is confidence-first at equal passes. One-shot gives a separate reference. Logistic regression tests whether the extra complexity of the MLP helps.

**What changed since the proposal.** Our mentor asked for clearer scorer inputs, suggested whole sentences, and wanted us to explain where confidence could fail. We moved from scattered masks to entire missing sentences, trained on the same mask type, and evaluated complete outputs. We then tested the milestone idea of letting guesses wait. A 0.5 correctness threshold took the MLP 41.48 passes on average on validation. An expected-error budget of six took 7.38. Fixing the quota was the cleaner way to isolate which positions to commit together. There were no additional milestone comments available when this draft was prepared.

## The model in one minute

1. Hide one interior sentence of known length in a 256-token WikiText-2 window. Both sides remain visible. A frozen, roughly 170M-parameter OpenWebText MDLM proposes the highest-probability token at every blank, excluding the mask token.
2. Rank blanks by top probability, logistic regression or a two-hidden-layer MLP. Both learned rankers score whether the current top guess matches the original token. The training target is a 0/1 label and the MLP uses binary cross-entropy. Only MDLM generates text.
3. The optional count rule tracks how many copies of each proposed token ID already occur in the generated gap plus how many higher-ranked guesses propose that ID this pass. Lower counts go first, then the original rank breaks ties. If the sorted guesses are [the, the, army, the], the first-pass counts are [0, 1, 0, 2]. For a quota of two, commit the first “the” and “army.” Duplicates remain possible.
4. Commit exactly ceil(remaining blanks / remaining passes), rerun MDLM and repeat. No edits to committed tokens. No extra MDLM calls for the rule. Speed comparisons count unmasking passes. No wall-clock speedup was established.

**Inputs to each scorer.** Top probability, top-two margin and entropy (3). Change of guess, unchanged transitions, confidence change and first-pass flag (4). Distance to visible text, masked run length, left/right mask flags and left/right confidence, with 1 for known neighbors (6). Confidence rank, difference from average masked confidence and number masked divided by 224 (3). The MLP gets no token IDs. The separate rule sees IDs. The December model dropped the milestone's planned-pass fraction to support variable schedules.

**Training.** Seed 53 for the sentence samples. Two 32-pass rollout orders (confidence and random) on 64 training sentences gave 80,236 correlated training rows, including 3,834 positives. A disjoint 16 validation sentences gave 19,466 checkpoint-selection rows. Standardized inputs, MLP 16 → 64 → 64 → 1 with ReLUs, 5,313 parameters, Adam at 0.001, batch 4,096, eight epochs, seed 0. Within-step AUROC was 0.5749 for confidence, 0.6541 for logistic regression and 0.6770 for MLP. These measure the ranking of guesses on stored trajectories. They cannot tell us how well a finished sentence reads.

## Evidence in chronological order

| Experiment | Data | What it established |
|---|---|---|
| [Original notebook](data/milestone1/historical-evidence.txt) | 40 test windows, 50% random masking | One-shot 40.8%, confidence 40.4%, greedy answer-key policy 51.4%. The oracle fills its quota even with wrong guesses. This is a diagnostic on scattered masks. |
| [Milestone whole sentences](data/milestone1/matched/results.json) | 48 validation windows, 1,991 masks, 32 passes | Confidence 78 hits, LR 108, MLP64 91, MLP128 104, one-shot 173. These rankers had 17 features. |
| [December validation](data/final_pass_pilot/results.csv) | Same 48 sentences, 17 articles | Tested adaptive schedules and the retrained 16-feature rankers. At eight fixed passes MLP recovered 132 versus 96 for confidence. |
| [Validation rule selection](data/commit_study/validation/results.csv) | Same 48 sentences | Plain MLP repeated 49.60% of token trigrams. Confidence repeated 18.63%. Confidence with counts reached 6.02% and met the guardrails. |
| [Primary comparison](data/commit_study/test/results.csv) | 128 test windows, 56 articles, 5,076 masks | Eight-pass confidence with counts vs plain confidence. Other methods and controls help explain the effect. |
| [Budget comparison](data/commit_study/budgets/FINDINGS.md) | Same 128 windows, 4, 8, 16, 32 passes | Three rankers × two rule settings × four budgets. The LR + rule comparison and additional budgets are exploratory. All six eight-pass outputs reproduce the original text, IDs and commit steps. |

We sampled nonoverlapping test windows (seed 4705, actual gaps 32–63 tokens), excluded overlaps with 300 reconstructed historical windows and checked the split and cache. Earlier exploration touched 52 of the 56 articles. The test passages are new, but article-level independence from earlier work is limited. Training and evaluation masks match. The rankers transfer from 32-pass confidence/random trajectories to other schedules and their own trajectories. One training seed and one frozen model limit generalization. Intervals resample whole articles in pairs 10,000 times with seed 53, without multiple-comparison adjustment.

## Eight-pass results

| Ranker | Rule | Exact hits / 5,076 | Exact % ↑ | BERTScore F1 ↑ | ROUGE-L ↑ | Sentences with repeated phrases ↓ | Repeated token trigrams ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| One-shot (one pass) | — | 427 | 8.41 | .8274 | 11.93 | 114/128 | 69.27% |
| Confidence | off | 254 | 5.00 | .8735 | 17.60 | 75/128 | 17.26% |
| Confidence | on | 243 | 4.79 | .8795 | 18.49 | 43/128 | 4.63% |
| Logistic | off | 332 | 6.54 | .8680 | 17.71 | 93/128 | 33.94% |
| Logistic | on | 259 | 5.10 | .8812 | 19.35 | 36/128 | 3.49% |
| MLP | off | 344 | 6.78 | .8590 | 15.72 | 88/128 | 43.78% |
| MLP | on | 243 | 4.79 | .8810 | 19.28 | 26/128 | 2.70% |

**Two different repetition measures.** The primary measure counts every GPT-2 token triple after its first occurrence within a gap, including punctuation and overlaps. There are 4,820 triples. The follow-up metric counts a sentence once if any three-word phrase repeats after case folding and stripping punctuation. Five reference sentences meet that criterion. BERTScore is gap-only raw DistilRoBERTa-base layer 5 F1. ROUGE-L is mean gap-only longest-common-subsequence F1 times 100. Exact means matching both token ID and position.

### Claims we can defend

- **Chosen comparison.** Confidence with counts cut repeated token trigrams from 832 to 223, a 73.2% relative reduction or −12.63 percentage points (95% interval −15.75 to −9.56). Exact recovery changed by −0.22 points (−0.68 to +0.26) and BERTScore by +.0060 (+.0033 to +.0089). The development tolerances were at most 1 point of exact loss and .005 of BERTScore loss on point estimates. These were project choices.
- **What looked like an MLP win.** Plain MLP gained 90 exact hits over confidence. Matches on a leading-space lowercase “the” and commas rose by 57 and 40, while other hits fell by seven. Shuffling each fill uniformly would preserve 193.25 expected hits for MLP vs 108.42 for confidence. The lead above that baseline is only 5.17 hits, +0.10 points (−0.42 to +0.64). This descriptive control measures placement given token frequencies.
- **What the MLP adds.** With the same rule, MLP and confidence tied on exact hits. MLP reduced sentence repetition by 13.28 points versus confidence, but its advantage over LR was uncertain (−7.81 points, interval −17.05 to +1.57). At 32 passes, confidence with the rule repeated in 22 sentences vs 29 for MLP with the rule.
- **ROUGE-L.** At eight passes, adding the rule to MLP gives +3.56 points (15.72 → 19.28, +22.6% relative). MLP with the rule vs plain confidence gives +1.68 points (+9.6% relative). The latter changes both components. MLP vs confidence with both using counts gives +0.79 points (−0.16 to +1.75). Report the comparison explicitly.
- **Across budgets.** Adding the rule lowered sentence repetition and raised BERTScore in 12/12 comparisons, raised ROUGE-L in 11/12 and lowered exact recovery in 12/12. The comparisons share examples. Eight-pass MLP with the rule uses 75% fewer calls than 32-pass plain confidence. That comparison changes both policy and rule. No claim of equal accuracy, factual correctness or fluency follows.
- **New checks after the PDF.** [Paired checks](data/ta_review/paired_checks.txt) show the MLP minus confidence exact gap at 4/8/16/32 passes went from +0.95/+1.77/+1.30/+1.04 points without counts to −0.16/0/+0.06/+0.24 with counts. At eight passes, the change in that difference was −1.77 points (−2.56 to −1.00). Of the 134 first-pass confidence commitments delayed by the rule, 26 stayed identical, 100 changed but stayed wrong, two became right and six became wrong. This is a paired description of different trajectories.

## Writing and unfinished work

See [report notes](report/README.md) for the revised opening, evidence for the Du Fu example and a proposed paragraph sequence. The two primary takeaways are the misleading exact-match advantage and a simple way to reduce loops under matched compute. Keep the negative findings and the regression in window 55691.

1. Review the proposed research question together. Finish introduction paragraphs four and five and verify author contributions. Add citations for the computational motivation and the closest repetition-aware decoding work.
2. If time permits, independently rate the [24 blinded pairs](data/commit_study/reading.md) for readability and context fit. Keep ties and neither, record judgments before opening the key, and disclose the raters. No human judgments have been collected.
3. For stronger neural evidence, compare confidence-only, stability, context and full 16-feature models, then repeat training with several seeds. Choose settings on validation. An additional independent article sample would help with generalization.
4. A future ranker could take duplicate counts as features or predict how commitments affect other blanks. Neither experiment is in the current results. No model size sweep or wall-clock benchmark is claimed.

The original notebook, proposals for extensions and older plans are historical context. The final papers and code are drafts for review. This branch does not represent a course submission.
