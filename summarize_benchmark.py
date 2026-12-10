"""Summarize runs over their shared losslessly tokenized documents."""
import argparse
import json
import math
from pathlib import Path


def summarize(runs):
    if len({r["quality_protocol"] for r in runs}) != 1:
        raise ValueError("Do not mix quality protocols.")
    if len({(r["threads"], r["max_context_tokens"], r["dtype"], r["device"],
             r["perf"]["requests"], r["perf"]["output_tokens_per_request"],
             r["perf"]["kv_cache"]) for r in runs}) != 1:
        raise ValueError("Use the same timing protocol for all models.")
    common = set.intersection(*(set(r["rows"]) for r in runs))
    if not common:
        raise ValueError("No held-out documents tokenized losslessly by all models.")
    for doc in common:
        if len({(r["rows"][doc]["sha256"], r["rows"][doc]["bytes"]) for r in runs}) != 1:
            raise ValueError(f"Scored bytes differ for document {doc}")
    print(f"Matched held-out documents: {len(common)}")
    print("| Model | Parameters | Bits/byte | Top-1* | TTFT p50/p95 (ms) | Decode tok/s | End-to-end chars/s | Peak RSS (MiB) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in runs:
        values = [r["rows"][k] for k in sorted(common)]
        nll = sum(v["nll"] for v in values)
        bytes_ = sum(v["bytes"] for v in values)
        acc = sum(v["correct"] for v in values) / sum(v["tokens"] for v in values)
        p = r["perf"]
        ram = "—" if r["peak_rss_mib"] is None else f'{r["peak_rss_mib"]:.0f}'
        print(f'| {r["model"]} | {r["parameters"]:,} | {nll / math.log(2) / bytes_:.3f} '
              f'| {acc:.1%} | {p["ttft_ms_median"]:.1f}/{p["ttft_ms_p95"]:.1f} '
              f'| {p["decode_tokens_s_median"]:.1f} | {p["output_chars_s_median"]:.1f} | {ram} |')
    print("\n*Top-1 token accuracy is comparable only when tokenizers match.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    a = p.parse_args()
    summarize([json.loads(path.read_text(encoding="utf-8")) for path in a.runs])
