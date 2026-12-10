"""Run and summarize the fixed three-seed HindiGPT quality experiment."""
import argparse
import json
import hashlib
from pathlib import Path
import statistics
import subprocess
import sys
import time

SEEDS = (11, 42, 73)
ROOT = Path(__file__).resolve().parent
CONFIG = ("--width", "128", "--heads", "4", "--layers", "4", "--seq-len", "64",
          "--vocab-size", "2048", "--epochs", "8", "--batch-size", "16",
          "--learning-rate", "0.001", "--byte-fallback")


def summarize(records, source_hash):
    models = [r["metrics"]["test"]["perplexity"] for r in records]
    baselines = [r["metrics"]["unigram_test"]["perplexity"] for r in records]
    tokenizers = {r["vocabulary_sha256"] for r in records}
    target_counts = {r["metrics"]["test"]["target_tokens"] for r in records}
    if len(tokenizers) != 1 or len(target_counts) != 1 or len(set(baselines)) != 1:
        raise ValueError("Runs do not share a tokenizer, test targets and baseline.")
    return dict(corpus_sha256=source_hash, seeds=list(SEEDS), train_args=list(CONFIG),
                model_test_mean=statistics.mean(models), model_test_sd=statistics.stdev(models),
                unigram_test_perplexity=baselines[0],
                paired_wins=sum(m < b for m, b in zip(models, baselines)), runs=records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", default=4, type=int)
    args = p.parse_args()
    if args.threads < 1:
        p.error("Use at least one CPU thread.")
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for seed in SEEDS:
        run = args.output / f"seed-{seed}"
        cmd = [sys.executable, str(ROOT / "train.py"), "--data", str(args.data),
               "--output", str(run), "--device", "cpu", "--threads", str(args.threads),
               "--seed", str(seed), *CONFIG]
        started = time.perf_counter()
        subprocess.run(cmd, check=True)
        elapsed = time.perf_counter() - started
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        vocabulary = (run / "tokenizer.vocab").read_bytes()
        records.append(dict(seed=seed, elapsed_s=round(elapsed, 3), metrics=metrics,
                            vocabulary_sha256=hashlib.sha256(vocabulary).hexdigest()))
    summary = summarize(records, hashlib.sha256(args.data.read_bytes()).hexdigest())
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}))


if __name__ == "__main__":
    main()
