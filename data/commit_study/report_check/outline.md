# Does a better guess make a better sentence?

**Question for the paper**
When a frozen language model fills a missing sentence in eight passes, how much does delaying duplicate guesses reduce repeated phrases, and what does a learned ranking model add?

## A focused report outline

1. **Motivation and related work.** Explain why filling several blanks simultaneously can lock in the same guess multiple times. Connect the TA’s suggestion about sentence infilling to the whole-sentence task. Place the method alongside prior work on learned unmasking and repetition in generation.
2. **Original experiment.** Show how exact recovery rose from 5.00% with confidence-first to 6.78% with the original MLP on these 128 passages. Of the 90 extra matches, lowercase “the” with a leading space contributed 57 and commas contributed 40. The net change on other tokens was −7. This follow-up analysis explains why the original objective deserves scrutiny.
3. **Method.** The frozen MDLM proposes tokens. The MLP learns to rank positions using 16 numerical features and a label for whether the current guess is correct. A separate rule prioritizes fewer copies of the same token, then uses the ranker to break ties. See the [training log](../../final_pass_pilot/adaptive/train.log) and [feature definitions](../features.py).
4. **Experiment.** Explain how 64 training sentences became 80,236 examples over two 32-pass decoding orders. Separate the 16 tuning sentences and 48 validation sentences from the 128 separately selected test windows. Hold the starting masks, the eight passes and the number of tokens filled per pass fixed across the iterative comparisons.
5. **Results.** Lead with the validation-selected confidence rule. Its primary measure fell from 17.26% to 4.63% of all within-gap three-token sequences. Add the neural and linear comparisons and the supplementary sentence analysis below. Present exact recovery and BERTScore alongside repetition. The logistic-plus-rule control was added after the main comparison.
6. **Error analysis and limits.** Describe one clear improvement and one regression using the [saved examples](../test/examples.json). In the Du Fu passage, the rule eliminated a run of commas but missed the original statement about a poem. Discuss the single training seed, reuse of articles despite excluding known prior windows, known gap length and the eight-pass evaluation. An optional blind reading can assess fluency and context fit. It cannot establish truth.

## Additional comparison from the saved outputs

A sentence counts once if any three consecutive words appear again in that sentence, ignoring case and punctuation. This supplementary measure differs from the primary fraction of repeated token triples. The original human sentences met this criterion in 5 of 128 cases.

| Ranking method | Without the rule | With the rule |
|---|---:|---:|
| Confidence | 75/128 | 43/128 |
| Logistic regression | 93/128 | 36/128 |
| MLP | 88/128 | 26/128 |

With the rule in both systems, the MLP alone avoided a repeated phrase on 24 passages and logistic regression alone avoided one on 14. Both repeated on 12, and neither repeated on 78. The MLP’s rate was 7.81 percentage points lower. A 95% paired interval for the MLP rate minus the logistic rate ran from −17.05 to +1.57 points. We cannot establish a consistent advantage over logistic regression. Against the original confidence-first decoder, the MLP with the rule reduced the rate by 38.28 points [29.03, 47.73]. Exact token accuracy slipped from 5.00% to 4.79%.

These are exploratory checks of existing eight-pass outputs. Intervals resample 56 articles jointly across methods 10,000 times with seed 53. See [paired counts](pairs.csv), [individual outcomes](occurrences.csv) and [original results](../FINDINGS.md).

## Optional review

Use the [new worksheet](reading.md) independently. This compares ordinary confidence-first and MLP plus the rule, so it measures the combined effect. It uses a random sample of 24 articles outside the previous worksheet and one passage per article, balanced across A and B using seed 4707. The review uses saved test outputs and has no ratings yet. After both readers finish, use key_after_review.csv to count wins for each method, ties, neither, and agreement between readers for each question. Report the two readers as project authors.

Regenerate these supplementary results with the existing token cache and locally cached GPT-2 tokenizer from the repo root.

```sh
HF_HUB_OFFLINE=1 uv run --offline --no-project --python 3.12 --with torch --with transformers --with numpy python data/commit_study/report_check/compare.py
```

See the [course guidance on evaluation and analysis](https://www.cs.columbia.edu/~johnhew/coms4705/assignments/final_proj/COMS4705%20Final%20Project%20Practical%20Tips.pdf) and [report description](https://www.cs.columbia.edu/~johnhew/coms4705/). This organization is a suggestion.
