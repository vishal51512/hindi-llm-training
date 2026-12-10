"""Watch local uploads and train versioned model/tokenizer pairs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile
from xml.etree import ElementTree

from lm_data import read_documents

ROOT = Path(__file__).resolve().parent
SUPPORTED = {".txt", ".pdf", ".docx"}


def extract_text(path):
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    if suffix == ".docx":
        with zipfile.ZipFile(path) as archive:
            root = ElementTree.fromstring(archive.read("word/document.xml"))
        return " ".join(node.text or "" for node in root.iter()
                        if node.tag.endswith("}t"))
    raise ValueError(f"Unsupported document: {path.name}")


def snapshot(data_path, uploads):
    groups = read_documents(data_path)
    records = [{"id": f"base-{split}-{i}", "split": split, "text": text}
               for split, docs in groups.items() for i, text in enumerate(docs)]
    seen = {record["text"] for record in records}
    for path in sorted(uploads.iterdir()):
        if not path.is_file() or path.is_symlink() or path.suffix.lower() not in SUPPORTED:
            continue
        text = " ".join(extract_text(path).split())
        if text and text not in seen:
            seen.add(text)
            doc_id = hashlib.sha256(text.encode("utf-8")).hexdigest()
            records.append({"id": f"upload-{doc_id}", "split": "train", "text": text})
    content = "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records)
    return content, sum(rec["id"].startswith("upload-") for rec in records)


def run_once(args):
    content, uploads = snapshot(args.data, args.uploads_dir)
    if not uploads:
        return False
    signature = hashlib.sha256(("tiny" if args.tiny else "default").encode() + content.encode()).hexdigest()
    marker = args.output / "latest.json"
    if marker.exists():
        state = json.loads(marker.read_text(encoding="utf-8"))
        if state["dataset_sha256"] == signature and (Path(state["run_dir"]) / "metrics.json").is_file():
            return False
    version = Path(tempfile.mkdtemp(prefix="run-", dir=args.output))
    corpus = version / "documents.jsonl"
    corpus.write_text(content, encoding="utf-8")
    run_dir = version / "model"
    cmd = [sys.executable, str(ROOT / "train.py"), "--data", str(corpus), "--output", str(run_dir)]
    if args.tiny:
        cmd += ["--width", "32", "--heads", "4", "--layers", "2", "--seq-len", "32",
                "--vocab-size", "256", "--epochs", "1", "--device", "cpu"]
    subprocess.run(cmd, check=True)
    temp_marker = version / "latest.json"
    temp_marker.write_text(json.dumps({"dataset_sha256": signature, "run_dir": str(run_dir),
                                      "upload_documents": uploads}, indent=2), encoding="utf-8")
    temp_marker.replace(marker)
    print(f"Published run with {uploads} unique uploaded document(s): {run_dir}")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Base JSONL with preassigned splits")
    p.add_argument("--uploads-dir", type=Path, default=Path("uploads"))
    p.add_argument("--output", type=Path, default=Path("runs/watcher"))
    p.add_argument("--poll-seconds", type=int, default=20)
    p.add_argument("--run-once", action="store_true")
    p.add_argument("--tiny", action="store_true", help="CPU smoke-test configuration")
    args = p.parse_args()
    if args.poll_seconds < 1:
        p.error("poll-seconds must be positive.")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    args.uploads_dir.mkdir(parents=True, exist_ok=True)
    if args.run_once:
        run_once(args)
        return
    while True:
        try:
            run_once(args)
        except (OSError, ValueError, ImportError, KeyError, subprocess.CalledProcessError) as exc:
            print(f"Training deferred: {exc}", file=sys.stderr)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
