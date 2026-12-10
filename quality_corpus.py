"""Build a held-out Hindi corpus with deterministic near-duplicate filtering."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import unicodedata
from urllib.parse import urlencode
from urllib.request import urlopen


DATASET = "wikimedia/wikipedia"
CONFIG = "20231101.hi"
ROWS = "https://datasets-server.huggingface.co/rows"
DEFAULT_OFFSETS = (10000, 30000, 50000, 70000, 90000, 110000, 130000, 150000)
SPLITS = ("train", "validation", "test")


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def clip(text, limit, minimum=160):
    text = normalize(text)
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0]
    count = sum("\u0900" <= c <= "\u097f" for c in text)
    return text if len(text) >= minimum and count >= len(text) * 0.50 else ""


def shingles(text):
    normalized = "".join(
        " " if unicodedata.category(c)[0] in ("P", "S") else c.casefold()
        for c in normalize(text)
    )
    words = normalized.split()
    return set(zip(words, words[1:], words[2:]))


class Deduplicator:
    """Reject candidates similar to any accepted document, before splitting."""
    def __init__(self, threshold=0.80):
        self.threshold = threshold
        self.texts = set()
        self.index = defaultdict(set)
        self.grams = []

    def add(self, text):
        text = normalize(text)
        if text in self.texts:
            return False
        grams = shingles(text)
        candidates = set()
        for gram in grams:
            candidates.update(self.index.get(gram, ()))
        for i in candidates:
            other = self.grams[i]
            if len(grams & other) / len(grams | other) >= self.threshold:
                return False
        i = len(self.grams)
        self.grams.append(grams)
        self.texts.add(text)
        for gram in grams:
            self.index[gram].add(i)
        return True


def fetch_rows(offset, count):
    query = urlencode(dict(dataset=DATASET, config=CONFIG, split="train",
                           offset=offset, length=count))
    with urlopen(ROWS + "?" + query, timeout=45) as response:
        return [item["row"] for item in json.load(response)["rows"]]


def build(rows, counts, max_chars, threshold, split_seed):
    target = sum(counts)
    dedup = Deduplicator(threshold)
    accepted, ids = [], set()
    stats = dict(seen=0, unsuitable=0, duplicate_ids=0, duplicate_texts=0)
    for row in rows:
        stats["seen"] += 1
        doc_id = str(row["id"])
        text = clip(row["text"], max_chars)
        if not text:
            stats["unsuitable"] += 1
        elif doc_id in ids:
            stats["duplicate_ids"] += 1
        elif not dedup.add(text):
            stats["duplicate_texts"] += 1
        else:
            ids.add(doc_id)
            accepted.append(dict(id=doc_id, url=row.get("url"), text=text))
        if len(accepted) == target:
            break
    if len(accepted) < target:
        raise ValueError(f"Found {len(accepted)} usable documents; need {target}.")
    accepted.sort(key=lambda d: hashlib.sha256(f'{split_seed}:{d["id"]}'.encode()).hexdigest())
    start = 0
    for split, count in zip(SPLITS, counts):
        for doc in accepted[start:start + count]:
            doc["split"] = split
        start += count
    return accepted, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--train-docs", type=int, default=320)
    p.add_argument("--validation-docs", type=int, default=40)
    p.add_argument("--test-docs", type=int, default=64)
    p.add_argument("--max-chars", type=int, default=640)
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--split-seed", type=int, default=2027)
    a = p.parse_args()
    counts = (a.train_docs, a.validation_docs, a.test_docs)
    if min(counts) < 1 or a.max_chars < 160 or not 0 < a.threshold <= 1:
        p.error("Use positive split counts, max-chars >= 160, and a threshold in (0, 1].")
    offsets = [(offset, 100) for offset in DEFAULT_OFFSETS]
    rows = (row for offset, size in offsets for row in fetch_rows(offset, size))
    docs, stats = build(rows, counts, a.max_chars, a.threshold, a.split_seed)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", encoding="utf-8", newline="\n") as out:
        for d in docs:
            out.write(json.dumps({k: d[k] for k in ("id", "split", "text")}, ensure_ascii=False) + "\n")
    manifest = dict(dataset=DATASET, config=CONFIG, offsets=offsets, split_seed=a.split_seed,
                    max_chars=a.max_chars, jaccard_threshold=a.threshold,
                    license="CC BY-SA 3.0 / GFDL; see the dataset card",
                    counts=dict(zip(SPLITS, counts)), filtering=stats,
                    sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),
                    documents=[{k: d[k] for k in ("id", "split", "url")} for d in docs])
    a.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"counts": manifest["counts"], "filtering": stats, "sha256": manifest["sha256"]}))


if __name__ == "__main__":
    main()
