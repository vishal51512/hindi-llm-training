"""Score Hindi text and measure batch-one CPU decoding without a KV cache."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import time

import torch
import torch.nn.functional as F
import sentencepiece as spm

from generate import LEGACY
from model import HindiGPT


PROMPTS = (
    "भारत में अनेक भाषाएँ बोली जाती हैं।",
    "बारिश के बाद गाँव की सड़क पर",
    "पुस्तकालय में बच्चों ने",
)


def load_model(args):
    if args.hf_model:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.hf_model, revision=args.revision, trust_remote_code=False)
        net = AutoModelForCausalLM.from_pretrained(args.hf_model, revision=args.revision,
                                                  trust_remote_code=False, use_safetensors=True).float().eval()
        prefix = next((v for v in (tok.bos_token_id, tok.eos_token_id) if v is not None), None)
        if prefix is None:
            raise ValueError("The external model must define a BOS or EOS token.")
        return (net, lambda s: tok.encode(s, add_special_tokens=False),
                lambda ids: tok.decode(ids, clean_up_tokenization_spaces=False, skip_special_tokens=True),
                lambda x: net(x, use_cache=False).logits, prefix, tok.unk_token_id,
                getattr(net.config, "max_position_embeddings", args.context))
    if args.run_dir:
        ckpt_path, tok_path = args.run_dir / "model.pt", args.run_dir / "tokenizer.model"
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        config, state = saved["config"], saved["model"]
    else:
        ckpt_path, tok_path = Path("hindi_gpt.pth"), Path("tokenizer/hindi.model")
        config, state = LEGACY, torch.load(ckpt_path, map_location="cpu", weights_only=True)
    tok = spm.SentencePieceProcessor(model_file=str(tok_path))
    net = HindiGPT(**config)
    net.load_state_dict(state)
    net.eval()
    # For legacy next-token scoring, use the first real token as context, not an unseen BOS.
    return net, tok.encode, tok.decode, net, (tok.bos_id() if args.run_dir else None), tok.unk_id(), config["seq_len"]


def score(forward, ids, context, prefix):
    stream = [prefix, *ids] if prefix is not None else ids
    stride = max(1, context // 2)
    nll, correct = 0.0, 0
    for start in range(1, len(stream), stride):
        end = min(start + stride, len(stream))
        begin = max(0, end - 1 - context)
        x = torch.tensor([stream[begin : end - 1]])
        targets = torch.tensor(stream[start:end])
        logits = forward(x)[0, start - 1 - begin :]
        nll += F.cross_entropy(logits, targets, reduction="sum").item()
        correct += (logits.argmax(-1) == targets).sum().item()
    return nll, correct, len(stream) - 1


def decode_speed(forward, encode, decode, context, prefix, repeats, new_tokens):
    first, decode_tps, chars_ps = [], [], []
    def run(prompt):
        tokens = encode(prompt)
        if prefix is not None:
            tokens.insert(0, prefix)
        start = time.perf_counter()
        for i in range(new_tokens):
            x = torch.tensor([tokens[-context:]])
            tokens.append(forward(x)[0, -1].argmax().item())
            if i == 0:
                first_time = time.perf_counter()
        end = time.perf_counter()
        return first_time - start, (new_tokens - 1) / (end - first_time), len(decode(tokens[-new_tokens:])) / (end - start)
    run(PROMPTS[0])
    for _ in range(repeats):
        for prompt in PROMPTS:
            a, b, c = run(prompt)
            first.append(1000 * a)
            decode_tps.append(b)
            chars_ps.append(c)
    return dict(ttft_ms_median=statistics.median(first),
                ttft_ms_p95=sorted(first)[math.ceil(.95 * len(first)) - 1],
                decode_tokens_s_median=statistics.median(decode_tps),
                output_chars_s_median=statistics.median(chars_ps), requests=len(first),
                output_tokens_per_request=new_tokens, kv_cache=False)


def peak_mib():
    try:
        import resource
    except ImportError:
        return None
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024 ** 2 if platform.system() == "Darwin" else 1024)


@torch.inference_mode()
def benchmark(args):
    torch.set_num_threads(args.threads)
    model, encode, decode, forward, prefix, unknown, limit = load_model(args)
    context = min(args.context, limit)
    test = [row for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()
            if (row := json.loads(line))["split"] == "test"]
    rows = {}
    skipped = []
    first_tokens_excluded = args.drop_first or prefix is None
    for doc in test:
        raw = " ".join(doc["text"].split())
        ids = encode(raw)
        if len(ids) < 2 or (unknown is not None and unknown in ids) or decode(ids) != raw:
            skipped.append(doc["id"])
            continue
        # For cross-tokenizer comparisons prefer a real BOS for all models.
        # Legacy models don't train BOS, so use an identical raw prefix as context.
        if args.drop_first:
            # Score the suffix after a shared raw-space boundary and require the
            # tokenizer's prefix to join unchanged to the full tokenization.
            boundary = raw.find(" ")
            if boundary < 0:
                skipped.append(doc["id"])
                continue
            pre_ids = encode(raw[:boundary])
            if not pre_ids or ids[:len(pre_ids)] != pre_ids or decode(pre_ids) != raw[:boundary]:
                skipped.append(doc["id"])
                continue
            scored_bytes = len(raw[boundary:].encode("utf-8"))
            nll, correct, n_tokens = score_suffix(forward, ids, context, len(pre_ids))
        else:
            scored_bytes = len(raw.encode("utf-8"))
            if prefix is None:
                raise ValueError("Use --drop-first to compare a legacy checkpoint without BOS.")
            nll, correct, n_tokens = score(forward, ids, context, prefix)
        if n_tokens > 0:
            rows[doc["id"]] = dict(nll=nll, correct=correct, tokens=n_tokens, bytes=scored_bytes,
                                  sha256=hashlib.sha256(raw.encode()).hexdigest())
    perf = decode_speed(forward, encode, decode, context, prefix, args.repeats, args.new_tokens)
    return dict(model=args.hf_model or (str(args.run_dir) if args.run_dir else "HindiGPT legacy"),
                revision=args.revision, parameters=sum(p.numel() for p in model.parameters()),
                hardware=platform.platform(), torch_version=torch.__version__, device="CPU",
                dtype="float32", threads=args.threads, max_context_tokens=context,
                quality_protocol="first-word-context" if first_tokens_excluded else "BOS",
                heldout_docs=len(test), skipped_docs=skipped, rows=rows, perf=perf, peak_rss_mib=peak_mib())


def score_suffix(forward, ids, context, first_target):
    nll, correct = 0.0, 0
    stride = max(1, context // 2)
    for start in range(first_target, len(ids), stride):
        end = min(start + stride, len(ids))
        begin = max(0, end - 1 - context)
        targets = torch.tensor(ids[start:end])
        logits = forward(torch.tensor([ids[begin:end - 1]]))[0, start - 1 - begin:]
        nll += F.cross_entropy(logits, targets, reduction="sum").item()
        correct += (logits.argmax(-1) == targets).sum().item()
    return nll, correct, len(ids) - first_target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    m = p.add_mutually_exclusive_group()
    m.add_argument("--run-dir", type=Path)
    m.add_argument("--hf-model")
    p.add_argument("--revision", help="Pin the external model to a known revision")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--context", type=int, default=128)
    p.add_argument("--new-tokens", type=int, default=16)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--drop-first", action="store_true", help="Use the first raw word as unscored context")
    a = p.parse_args()
    if min(a.context, a.new_tokens) < 2 or min(a.repeats, a.threads) < 1:
        p.error("Provide context/new-tokens >= 2 and positive repeats/threads.")
    result = benchmark(a)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**result, "rows": len(result["rows"])}, indent=2))


if __name__ == "__main__":
    main()
