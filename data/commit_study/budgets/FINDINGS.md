# Can fewer decoding passes recover a missing sentence?

We ran confidence-first, logistic regression and an MLP with the repetition rule off and on at 4, 8, 16 and 32 model passes. All 24 runs used the same 128 WikiText-2 test passages, masking one entire sentence per passage. The frozen MDLM proposed each token. The three methods ranked positions. The rule prioritized guesses with fewer copies already in the fill or earlier in the current ranking.

## What changed when we turned the rule on?

Relative to the same ranker at the same budget, the rule reduced the share of sentences with repeated three-word sequences and increased BERTScore in all 12 comparisons. ROUGE-L increased in 11. The remaining comparison, confidence-first at 16 passes, went from 18.31 to 18.30. Exact recovery declined in all 12 comparisons. These are point estimates on the same examples. The 12 comparisons share data.

A breakdown helps explain why the metrics disagree. At eight passes, the MLP with the rule recovered 243 exact tokens versus 344 without it. Matches on lowercase “the” with a leading space and on commas fell from 164 to 56. On all other token IDs combined, hits rose from 180 to 187. The rule lost 101 exact hits overall even as ROUGE-L rose from 15.72 to 19.28.

## Where does the MLP help?

At eight passes, ordinary confidence-first produced a repeated phrase in 75 sentences. Confidence with the rule reduced this to 43, logistic regression with the rule to 36, and the MLP with the rule to 26. The MLP advantage over logistic regression at eight passes was uncertain. The 95% paired interval for MLP minus logistic repetition was −17.05 to +1.57 percentage points. At 32 passes the MLP with the rule produced 29 sentences with repeats, compared with 23 for logistic regression and 22 for confidence with the same rule. The evidence favors using the rule more consistently than choosing one ranker.

## Decoding budget

In an exploratory comparison, the eight-pass MLP with the rule used 75% fewer forward passes than ordinary 32-pass confidence-first. The largest differences were in repeated phrases and recovery of original wording in order. Each interval below resamples whole articles 10,000 times.

| Measure | MLP with rule, 8 | Confidence, 32 | Difference and paired 95% interval |
|---|---:|---:|---:|
| Exact token recovery | 4.79% | 4.57% | +0.22 points [−0.47, +0.96] |
| BERTScore F1 | 0.8810 | 0.8805 | +0.0005 [−0.0021, +0.0034] |
| ROUGE-L F1 | 19.28 | 17.70 | +1.58 [0.38, 2.80] |
| Sentences with repeated phrases | 20.3% | 47.7% | −27.34 points [−37.50, −17.39] |

The exact and BERTScore differences remain uncertain. Pass counts quantify model calls, and wall-clock speed was outside this comparison. The results concern a single frozen base model and one training seed. The same test sample was used in the earlier eight-step analysis. The comparisons are exploratory, and none of the four scores establishes factual correctness or fluency.

[All scores and figures](comparison.pdf) · [Paired results](side_by_side.csv) · [Uncertainty estimates](contrasts.csv) · [Reproduction and metric definitions](REPRODUCE.md)
