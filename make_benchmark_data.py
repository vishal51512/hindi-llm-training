"""Build a small, reproducible Hindi Wikipedia engineering benchmark."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import unicodedata

DATASET = "wikimedia/wikipedia"
CONFIG = "20231101.hi"
SOURCE = "https://huggingface.co/datasets/wikimedia/wikipedia"
ROWS = "https://datasets-server.huggingface.co/rows"


def build(out, offset, counts, chars):
    docs = []
    seen = set()
    # Start away from the first few articles; preserve the sampled IDs in the manifest.
    for page in range(8):
        query = urlencode(dict(dataset=DATASET, config=CONFIG, split="train",
                               offset=offset + page * 32, length=32))
        with urlopen(ROWS + "?" + query, timeout=45) as response:
            items = json.load(response)["rows"]
        for item in items:
            row = item["row"]
            text = unicodedata.normalize("NFC", " ".join(row["text"].split()))
            if len(text) > chars:
                text = text[:chars].rsplit(" ", 1)[0]
            devanagari = sum("\u0900" <= c <= "\u097f" for c in text)
            if len(text) < 120 or devanagari < len(text) * 0.50 or text in seen:
                continue
            seen.add(text)
            docs.append((str(row["id"]), row.get("url"), text))
        if len(docs) >= sum(counts):
            break
    if len(docs) < sum(counts):
        raise ValueError(f"Only {len(docs)} suitable documents found; needed {sum(counts)}.")
    # Stable ordering avoids putting adjacent source rows in the same split by default.
    docs = sorted(docs, key=lambda row: hashlib.sha256(("hindigpt-pilot:" + row[0]).encode()).hexdigest())
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    with out.open("w", encoding="utf-8", newline="\n") as file:
        start = 0
        for split, count in zip(("train", "validation", "test"), counts):
            for doc_id, url, text in docs[start : start + count]:
                file.write(json.dumps(dict(id=doc_id, split=split, text=text), ensure_ascii=False) + "\n")
                manifest_rows.append(dict(id=doc_id, split=split, url=url))
            start += count
    manifest = dict(source=SOURCE, dataset=DATASET, config=CONFIG, offset=offset,
                    max_chars=chars, counts=counts, sampled_docs=manifest_rows,
                    sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--offset", type=int, default=1000)
    p.add_argument("--train-docs", type=int, default=64)
    p.add_argument("--validation-docs", type=int, default=12)
    p.add_argument("--test-docs", type=int, default=20)
    p.add_argument("--max-chars", type=int, default=420)
    a = p.parse_args()
    if min(a.train_docs, a.validation_docs, a.test_docs, a.max_chars) < 1:
        p.error("counts and max-chars must be positive")
    build(a.output, a.offset, (a.train_docs, a.validation_docs, a.test_docs), a.max_chars)
