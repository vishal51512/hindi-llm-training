# HindiGPT: held-out Hindi quality vs. CPU inference speed

## Reproduce the pilot

Install the project's usual requirements, then the benchmark extras:

```sh
python -m pip install -r requirements.txt -r requirements-benchmark.txt
python make_benchmark_data.py --output runs/benchmark/wikipedia.jsonl --train-docs 96 --validation-docs 16 --test-docs 24 --max-chars 600
python train.py --data runs/benchmark/wikipedia.jsonl --output runs/benchmark/base --device cpu --threads 4 --epochs 1 --batch-size 8 --seed 42
python train.py --data runs/benchmark/wikipedia.jsonl --output runs/benchmark/wide --device cpu --threads 4 --epochs 1 --batch-size 8 --seed 42 --width 448 --heads 7 --layers 8
python benchmark_hindi.py --data runs/benchmark/wikipedia.jsonl --drop-first --output runs/benchmark/legacy.json
python benchmark_hindi.py --data runs/benchmark/wikipedia.jsonl --drop-first --run-dir runs/benchmark/base --output runs/benchmark/base.json
python benchmark_hindi.py --data runs/benchmark/wikipedia.jsonl --drop-first --run-dir runs/benchmark/wide --output runs/benchmark/wide.json
python benchmark_hindi.py --data runs/benchmark/wikipedia.jsonl --drop-first --hf-model HuggingFaceTB/SmolLM2-135M --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --output runs/benchmark/smollm.json
python summarize_benchmark.py runs/benchmark/base.json runs/benchmark/wide.json runs/benchmark/smollm.json
python -m unittest discover -s checks -v
```

Use fresh training output directories or remove only your own old runs before
repeating. The measured run used PyTorch 2.8.0+cpu. The default benchmark uses
four CPU threads, FP32, and a 128-token context cap for every model.

## Method

- **Data:** [Hindi Wikipedia, 20231101 snapshot](https://huggingface.co/datasets/wikimedia/wikipedia),
  supplied under CC BY-SA 3.0 and GFDL as noted in the dataset card. The
  [sample manifest](../benchmarks/wikipedia.manifest.json) records article IDs,
  source URLs, split assignments, and the fixture hash. The repo does not
  redistribute the text or the trained pilot weights. This local pilot used
  Wikipedia instead of Sangraha because the Hindi Wikipedia data endpoint was
  accessible. A larger independently sourced corpus is needed for stronger claims.
- **Controlled scaling:** Train both HindiGPT variants from scratch on the
  same 96 training documents, with 16 validation and 24 test documents, one
  epoch, seed 42, the same tokenizer pieces and the same sequence length.
  Exact duplicate text was filtered; near-duplicate detection was not done.
  The default training script fits an add-one-smoothed unigram on training
  targets as a sanity-check quality baseline.
- **Cross-tokenizer quality:** Match documents across models after excluding
  unknown-token outputs and text that does not round-trip through a tokenizer.
  The first raw word supplies context; score only the remaining UTF-8 bytes
  whose boundary aligns with tokenization. Bits per byte (BPB) is the summed
  next-token negative log likelihood in bits divided by those bytes. Lower is
  better. Compare next-token top-1 accuracy only within the shared HindiGPT
  tokenizer; it is not a downstream task accuracy.
- **Runtime:** One warm-up, then 15 requests (three Hindi prompts, five
  repetitions), greedy decoding of exactly 16 tokens, batch size 1 and **no
  KV cache** for every model. First-token latency excludes loading and input
  tokenization. Decode tokens/s excludes the first token; output characters/s
  includes generation through the last token but excludes rendering. Peak RSS
  is whole-process high-water memory on Linux, including model load and imports.
- **Scope:** The external [SmolLM2-135M Base](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
  checkpoint is an English-first speed and quality reference, not a controlled
  scaling comparison. Either released checkpoint may have seen overlapping
  public text during pretraining. The held-out split only guarantees these
  documents were not used by the two pilot HindiGPT training runs.

## Measured results

Host: Linux, AMD EPYC 9V74; each model used four CPU threads. These are
results from this host and pilot, not a claim about another machine.

Matched held-out documents: **17 of 24**
| Model | Parameters | Bits/byte | Top-1* | TTFT p50/p95 (ms) | Decode tok/s | End-to-end chars/s | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HindiGPT Small | 10,788,304 | 1.296 | 4.1% | 3.6/4.7 | 224.0 | 223.9 | 289 |
| HindiGPT Wide | 29,892,432 | 1.225 | 5.3% | 9.5/12.2 | 84.5 | 236.3 | 435 |
| HuggingFaceTB/SmolLM2-135M | 134,515,008 | 1.026 | 51.8% | 85.5/164.6 | 10.2 | 8.4 | 1083 |

*Top-1 token accuracy is comparable only when tokenizers match.

The wider model lowered matched-set BPB from 1.296 to 1.225, while median
first-token latency rose from 3.6 ms to 9.5 ms. Both pilot models saw the same
11,067 next-token targets during training. Across the full test set, on their
shared tokenizer, perplexity was 3801.9 (small),
2414.0 (wide), and 2190.4
(unigram). The unigram still won, and one seed and a small corpus do not
establish a reliable scaling trend.

The legacy checkpoint (12,979,840 parameters) decoded at
195.6 tokens/s, with median first-token latency
of 4.5 ms and peak RSS of 306 MiB.
Only 1 of 24 documents passed the legacy tokenizer's lossless
round-trip and prefix checks, so we omit its quality score rather than rank
models on that single document. An optional training flag,
`--byte-fallback`, preserves rare UTF-8 symbols; it passed a separate smoke
run but was not used for the numbers above.

This benchmark evaluates next-token prediction, not chat or sentiment
classification accuracy. The next useful experiments are a larger
deduplicated corpus with byte fallback, three or more seeds, and a separate
cached-vs-uncached inference comparison.
