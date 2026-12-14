# Semantic evaluation of the frozen sentence fills

Score only the text inside the original gap. This evaluation uses the exact saved predictions from the December 11 pass-count pilot and the milestone archive. The generator, sentences, token guesses and pass counts are identical to that pilot. Each of the 48 WikiText-2 validation sentences contributes equally to mean BERTScore F1. Token-exact accuracy pools the 1,991 masked tokens.

The evaluator is DistilRoBERTa-base at revision `fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b`, using layer 5, the fast tokenizer, no IDF, raw F1 and CPU inference. This compact encoder fits on the available local disk. The December repository default uses RoBERTa-large, baseline rescaling and three visible tokens of context on each side. These settings produce different score scales. Raw BERTScore is a continuous similarity measure. The experiment does not use it to decide which tokens the decoder commits.

To reproduce, unpack the December pass-pilot packet on the milestone evidence checkout and put this folder beneath `data/final_pass_pilot/`. In a project environment with the GPT-2 tokenizer already cached, install `bert-score==0.3.13` and run:

```sh
.venv/bin/python data/final_pass_pilot/semantic/score_gaps.py
```

Alternatively pass `--model-folder /path/to/pinned/distilroberta-base` to use predownloaded weights. Tested with torch 2.15.0, transformers 5.24.0, tokenizers 0.23.3 and bert-score 0.3.13. No MDLM forward passes are needed for scoring.

- `results.csv` contains every available configuration in the pilot summary.
- `per_sentence.csv` contains generated and original text, position-aligned token hits, and BERTScore for each row.
- `differences.csv` reports paired mean differences in raw F1, with 95% bootstrap intervals from 10,000 resamples of the 17 validation articles.
- `metric_checks.csv` compares a single real reference with an exact copy, a manually constructed paraphrase, a direction reversal, and an existing reference from another article. These examples check the judge’s behavior and are excluded from the method results.

At eight fixed passes the December MLP recovered 6.63% of the original tokens and scored 0.851 on semantic similarity. Confidence-first recovered 4.82% and scored 0.877. The MLP minus confidence difference in mean BERTScore F1 was −0.0267 (paired article-bootstrap interval −0.0348 to −0.0184). A wrong-direction control scored 0.993, illustrating why a high similarity score alone cannot establish that the generated sentence preserved the original facts.

[BERTScore method and authors’ implementation](https://github.com/Tiiiger/bert_score)
