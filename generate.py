"""Generate a Hindi completion from a paired model and tokenizer."""
import argparse
from pathlib import Path

import sentencepiece as spm
import torch

from model import HindiGPT

LEGACY = dict(vocab_size=16000, d_model=256, num_heads=8, num_layers=6,
              hidden_dim=1024, seq_len=128)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, help="A run produced by train.py")
    p.add_argument("--prompt", default="भारत")
    p.add_argument("--max-new-tokens", type=int, default=30)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    if min(args.max_new_tokens, args.top_k, args.threads) < 1 or args.temperature <= 0:
        p.error("max-new-tokens, top-k, threads and temperature must be positive.")
    torch.set_num_threads(args.threads)
    checkpoint = args.run_dir / "model.pt" if args.run_dir else Path("hindi_gpt.pth")
    token_path = args.run_dir / "tokenizer.model" if args.run_dir else Path("tokenizer/hindi.model")
    tokenizer = spm.SentencePieceProcessor(model_file=str(token_path))
    saved = torch.load(checkpoint, map_location=args.device, weights_only=True)
    config, state = (saved["config"], saved["model"]) if args.run_dir else (LEGACY, saved)
    if tokenizer.get_piece_size() != config["vocab_size"]:
        p.error("Checkpoint and tokenizer have different vocabulary sizes.")
    model = HindiGPT(**config).to(args.device)
    model.load_state_dict(state)
    model.eval()
    sampled = tokenizer.encode(args.prompt)
    if args.run_dir:
        sampled.insert(0, tokenizer.bos_id())
    if not sampled:
        p.error("Provide a non-empty prompt.")
    rng = torch.Generator(device=args.device).manual_seed(args.seed)
    with torch.inference_mode():
        for _ in range(args.max_new_tokens):
            x = torch.tensor([sampled[-config["seq_len"]:]], device=args.device)
            logits = model(x)[0, -1] / args.temperature
            if args.run_dir:
                logits[[tokenizer.pad_id(), tokenizer.bos_id()]] = -torch.inf
            values, indices = logits.topk(min(args.top_k, logits.numel()))
            token = indices[torch.multinomial(values.softmax(0), 1, generator=rng)].item()
            if args.run_dir and token == tokenizer.eos_id():
                break
            sampled.append(token)
    print(tokenizer.decode(sampled))


if __name__ == "__main__":
    main()
