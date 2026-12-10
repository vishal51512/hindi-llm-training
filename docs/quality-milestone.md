# HindiGPT quality milestone: larger corpus, three runs

## Reproduce

From the project root, with Python 3.11/3.12:

```sh
python -m pip install -r requirements.txt
python quality_corpus.py --output runs/quality/corpus.jsonl
python quality_runs.py --data runs/quality/corpus.jsonl --output runs/quality/experiment --threads 4
python quality_baseline.py --data runs/quality/corpus.jsonl --run-dir runs/quality/experiment/seed-11
python -m unittest discover -s checks -v
```

The experiment output folder must be new. The run uses a 4-layer, width-128
decoder, a 64-token window, SentencePiece BPE with a 2,048-token vocabulary and
UTF-8 byte fallback, eight epochs, and random seeds 11, 42 and 73. The same
dataset, tokenizer and training settings are used for all three runs. Each run
selects a checkpoint using validation perplexity; the test data is never used
to select it. The goal is to see whether a modest model reliably beats a token
frequency baseline before spending compute on a wider network.

## Data and evaluation

- [Hindi Wikipedia, 20231101 snapshot](https://huggingface.co/datasets/wikimedia/wikipedia),
  distributed under the dataset card's CC BY-SA 3.0 and GFDL terms. The
  [manifest](../benchmarks/quality-corpus.manifest.json) includes source article
  URLs, selected IDs, document splits and the input SHA-256. No Wikipedia text
  or trained model weights are included in this repository change.
- Sample Hindi articles from spaced source offsets. Normalize whitespace and
  Unicode, trim at a word boundary, remove exact duplicates, and reject
  clipped texts whose word-trigram Jaccard similarity to a retained document is
  at least 0.80. Apply the filter **before** assigning disjoint article IDs to
  320 training, 40 validation and 64 test documents. The lexical filter can
  miss paraphrases and related articles.
- Fit the tokenizer on training text only. Compare **test perplexity** against
  an add-one unigram and a bigram with a fixed 10-pseudocount unigram prior, both
  fit on the same training token targets. Every model is evaluated on the same
  test token targets; lower is better.

## Results

The filter retained **424 documents**, rejecting 97 exact or near-duplicate
texts and 136 unsuitable rows from the 657 it checked. The three runs trained
the same **1,327,872-parameter** architecture and
scored **11,079 next-token targets across 64 held-out articles**.

| Run | Best validation epoch | Held-out perplexity |
| --- | ---: | ---: |
| HindiGPT seed 11 | 6 | 160.39 |
| HindiGPT seed 42 | 6 | 152.66 |
| HindiGPT seed 73 | 6 | 150.97 |
| HindiGPT mean (sample SD) | | 154.67 (±5.02) |
| Add-one unigram | | 734.20 |
| Unigram-backed bigram | | 156.58 |

HindiGPT beat the unigram in **3/3** runs and the bigram in
**2/3**. The mean was 78.9% lower than the unigram,
but the difference from the bigram was small relative to seed variation.
This supports a reproducible gain over the unigram on this split, not a
reliable win over the bigram or evidence of general Hindi fluency. The old
scaling pilot used a different corpus, tokenizer and training budget, so its
perplexity numbers cannot be compared directly with these.

The [recorded metrics](../benchmarks/quality-results.json) include the three
complete validation curves and training wall times. The next controlled
quality test is to train the larger architecture on this same tokenizer,
split and training-token budget rather than changing all three together.
