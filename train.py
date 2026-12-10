"""Train and evaluate HindiGPT on explicit document-level splits."""
import argparse
import json
import math
import random
import textwrap
from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lm_data import IGNORE, TokenWindows, read_documents, unigram_log_probs
from model import HindiGPT


def perplexity(model, loader, device, unigram=None):
    if model is not None:
        model.eval()
    total_loss, count = 0.0, 0
    with torch.inference_mode():
        for x, y in loader:
            real = y != IGNORE
            count += real.sum().item()
            if unigram is not None:
                total_loss -= unigram[y[real]].sum().item()
            else:
                logits = model(x.to(device))
                total_loss += F.cross_entropy(
                    logits.transpose(1, 2), y.to(device),
                    ignore_index=IGNORE, reduction="sum",
                ).item()
    return {"perplexity": math.exp(total_loss / count), "target_tokens": count}


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    groups = read_documents(args.data)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    text_path = output / "train.txt"
    # SentencePiece limits input line length; chunk train documents for its input only.
    tokenizer_lines = (line for doc in groups["train"] for line in textwrap.wrap(doc, width=700))
    text_path.write_text("\n".join(tokenizer_lines) + "\n", encoding="utf-8")
    prefix = output / "tokenizer"
    spm.SentencePieceTrainer.train(
        input=str(text_path), model_prefix=str(prefix),
        vocab_size=args.vocab_size, model_type="bpe", hard_vocab_limit=False,
        shuffle_input_sentence=False, num_threads=1,
        byte_fallback=args.byte_fallback,
        normalization_rule_name="identity" if args.byte_fallback else "nmt_nfkc",
        pad_id=3, unk_id=0, bos_id=1, eos_id=2, minloglevel=2,
    )
    tokenizer = spm.SentencePieceProcessor(model_file=str(prefix) + ".model")
    cfg = dict(vocab_size=tokenizer.get_piece_size(), d_model=args.width,
               num_heads=args.heads, num_layers=args.layers,
               hidden_dim=4 * args.width, seq_len=args.seq_len)
    sets = {k: TokenWindows(v, tokenizer, args.seq_len) for k, v in groups.items()}
    loaders = {
        k: DataLoader(v, batch_size=args.batch_size, shuffle=k == "train")
        for k, v in sets.items()
    }
    model = HindiGPT(**cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    metrics = {
        "seed": args.seed, "device": str(device), "config": cfg,
        "parameters": sum(p.numel() for p in model.parameters()),
        "documents": {k: len(v) for k, v in groups.items()}, "epochs": [],
    }
    best = float("inf")
    checkpoint = output / "model.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss, train_tokens = 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            n = (y != IGNORE).sum().item()
            loss = F.cross_entropy(logits.transpose(1, 2), y, ignore_index=IGNORE)
            loss.backward()
            opt.step()
            train_loss += loss.item() * n
            train_tokens += n
        validation = perplexity(model, loaders["validation"], device)
        row = {"epoch": epoch, "train_loss": train_loss / train_tokens, **validation}
        metrics["epochs"].append(row)
        print(json.dumps(row))
        if validation["perplexity"] < best:
            best = validation["perplexity"]
            metrics["best_epoch"] = epoch
            torch.save({"model": model.state_dict(), "config": cfg}, checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model"])
    metrics["test"] = perplexity(model, loaders["test"], device)
    metrics["unigram_test"] = perplexity(
        None, loaders["test"], "cpu", unigram_log_probs(sets["train"], cfg["vocab_size"])
    )
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ("test", "unigram_test")}))
    return metrics


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="examples/hindi_smoke.jsonl")
    p.add_argument("--output", required=True, help="A new run directory")
    p.add_argument("--vocab-size", type=int, default=16000)
    p.add_argument("--byte-fallback", action="store_true",
                   help="Use identity normalization and a UTF-8 fallback for rare characters")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", choices=("cpu", "cuda"))
    return p


if __name__ == "__main__":
    p = parser()
    args = p.parse_args()
    if (min(args.width, args.heads, args.layers, args.seq_len, args.epochs, args.batch_size) < 1
            or args.width % args.heads or args.threads < 0 or args.learning_rate <= 0):
        p.error("Use positive model/training dimensions and a width divisible by heads.")
    train(args)
