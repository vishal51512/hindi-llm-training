"""Evaluate a unigram-backed bigram on the same HindiGPT token targets."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import sentencepiece as spm

from lm_data import TokenWindows, read_documents


def pairs(windows):
    for ids in windows.examples:
        yield from zip(ids[:-1], ids[1:])


def evaluate(train, test, vocab_size, weight=10.0):
    contexts, outcomes, transitions = Counter(), Counter(), Counter()
    for x, y in pairs(train):
        contexts[x] += 1
        outcomes[y] += 1
        transitions[x, y] += 1
    total = outcomes.total() + vocab_size
    nll, n = 0.0, 0
    for x, y in pairs(test):
        prior = (outcomes[y] + 1) / total
        conditional = (transitions[x, y] + weight * prior) / (contexts[x] + weight)
        nll -= math.log(conditional)
        n += 1
    if not n:
        raise ValueError("Empty test token stream.")
    return {"test_perplexity": math.exp(nll / n), "test_tokens": n, "unigram_prior_weight": weight}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    a = p.parse_args()
    docs = read_documents(a.data)
    tokenizer = spm.SentencePieceProcessor(model_file=str(a.run_dir / "tokenizer.model"))
    config = json.loads((a.run_dir / "metrics.json").read_text(encoding="utf-8"))["config"]
    dataset = lambda split: TokenWindows(docs[split], tokenizer, config["seq_len"])
    print(json.dumps(evaluate(dataset("train"), dataset("test"), config["vocab_size"])))
