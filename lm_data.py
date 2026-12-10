"""Document-level splits and causal next-token examples."""
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

SPLITS = ("train", "validation", "test")
IGNORE = -100


def read_documents(path):
    groups = {split: [] for split in SPLITS}
    seen_ids, seen_texts = set(), set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        doc_id, split, text = (record[key] for key in ("id", "split", "text"))
        text = " ".join(text.split())
        if split not in groups or not text or doc_id in seen_ids or text in seen_texts:
            raise ValueError(f"Invalid or duplicate document: {doc_id}")
        groups[split].append(text)
        seen_ids.add(doc_id)
        seen_texts.add(text)
    if any(not groups[split] for split in SPLITS):
        raise ValueError("Provide at least one document in each train, validation and test split.")
    return groups


class TokenWindows(Dataset):
    def __init__(self, documents, tokenizer, seq_len):
        self.examples = []
        for text in documents:
            ids = [tokenizer.bos_id(), *tokenizer.encode(text), tokenizer.eos_id()]
            for start in range(0, len(ids) - 1, seq_len):
                self.examples.append(ids[start : start + seq_len + 1])
        self.seq_len = seq_len
        self.pad = tokenizer.pad_id()

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        ids = self.examples[index]
        pad_count = self.seq_len + 1 - len(ids)
        return (
            torch.tensor(ids[:-1] + [self.pad] * pad_count, dtype=torch.long),
            torch.tensor(ids[1:] + [IGNORE] * pad_count, dtype=torch.long),
        )


def unigram_log_probs(dataset, vocab_size):
    counts = torch.ones(vocab_size, dtype=torch.float64)
    for example in dataset.examples:
        counts += torch.bincount(torch.tensor(example[1:]), minlength=vocab_size)
    return (counts / counts.sum()).log()
