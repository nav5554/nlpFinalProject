# Choosing which guesses to commit together in sentence infilling

**Research question**
When a frozen masked diffusion language model fills a missing sentence in eight passes, can delaying duplicate token guesses reduce repeated phrases compared with confidence-first decoding while preserving exact token recovery within one percentage point?

## How we addressed proposal feedback

The TA liked the concrete idea and asked for clearer MLP inputs, a setting where confidence could fail, and experiments that would explain a negative result. The milestone moved to whole sentences. We now isolate a failure of choosing several guesses at once. Multiple blanks can all favor the same word. A good score for each blank in isolation can produce a poor sentence when all those choices become permanent.

The frozen 170M MDLM proposes one token per blank. The current MLP sees 16 numbers per guess. These describe confidence, margin, entropy, changes since prior passes, nearby masks and their confidence, gap length, distance to visible text, relative confidence and fraction masked. The December code dropped the milestone's step fraction. Two 64-unit hidden layers predict whether that guess matches the original token. The score ranks positions. Only the MDLM supplies text.

Our new rule counts copies of each token already committed in the gap. When ranking candidates, each additional copy proposed in this pass gets the next higher count. Lower counts go first, with confidence or the learned score breaking ties. Later passes can reconsider deferred blanks. Repeats remain possible.

## Experiment and results

We chose confidence plus counts on 48 validation sentences and locked the comparison before decoding 128 fresh WikiText-2 test passages from 56 articles (seed 4705). Each 256-token passage hid one interior sentence of known length, 32–63 tokens. All eight-pass methods used identical masks and committed the same number of tokens at each pass. One-shot is a separate reference.

| Policy | Repeated three-token sequences ↓ | Exact token matches ↑ | BERTScore F1 ↑ |
|---|---:|---:|---:|
| One-shot, one pass | 69.27% | 8.41% | 0.8274 |
| Confidence-first | 17.26% | 5.00% | 0.8735 |
| Logistic regression | 33.94% | 6.54% | 0.8680 |
| MLP | 43.78% | 6.78% | 0.8590 |
| **Confidence + counts, primary** | **4.63%** | **4.79%** | **0.8795** |
| MLP + counts, secondary | 2.70% | 4.79% | 0.8810 |
| Logistic + counts, exploratory follow-up | 3.49% | 5.10% | 0.8812 |

The primary rule cut repeated three-token sequences from 832 to 223 of 4,820, a **73% reduction**. Each occurrence after the first within a fill counts. Repetition decreased in 76 sentences, increased in 17 and tied in 35. Spacing out adjacent choices alone left repetition at 17.55%. After stripping punctuation and counting lowercase word triples, repetition still fell from 14.15% to 4.15%.

Paired 95% intervals from 10,000 article resamples gave a repetition change of −12.63 percentage points [−15.75, −9.56], a raw gap-only BERTScore change of +0.0060 [+0.0033, +0.0089] and an exact change of −0.22 points [−0.68, +0.26]. We recovered 243 versus 254 of 5,076 tokens. This met our exploratory tolerances established before evaluation (at most 1 point less exact recovery and 0.005 less BERTScore). The tolerances are project choices.

## What the neural model adds

The original MLP gained 90 exact hits over confidence. A follow-up breakdown found 57 more matches on lowercase “the” with a leading space, 40 more on commas and seven fewer on all other tokens combined. Exact accuracy rewarded repetition. With counts, the MLP reduced repetition a further 1.93 points versus confidence with counts [0.26, 3.79] and tied its exact total. Its advantage over logistic with counts remains uncertain [−1.89, +0.35] points for MLP minus logistic.

The clearest contribution is a way to reduce loops at fixed compute. In the Du Fu example, the rule eliminated 17 repeated triples but still missed the original claim about a poem. BERTScore measures similarity and cannot establish truth. See [opposite outcomes](test/examples.json). These results cover one training seed, scorers trained on 32-pass trajectories, and eight-pass decoding. No sampled window overlapped the 300 reconstructed prior windows, though 52 articles appeared in earlier work. The next check should be a blinded paired reading for coherence and consistency with surrounding text.

[Reproduction instructions](REPRODUCE.md) · [Protocol](protocol.txt) · [Full comparisons](test/differences.csv) · [Exploratory control](exploratory/differences.csv) · [Token counts](hit_breakdown.csv)

[Optional blind reading exercise](reading.md) covers 24 pairs, with no human judgments collected yet.
