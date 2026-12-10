import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from custom_agent import snapshot
from lm_data import IGNORE, TokenWindows, read_documents, unigram_log_probs

FIXTURE = Path(__file__).resolve().parents[1] / "examples/hindi_smoke.jsonl"


class FakeTokenizer:
    def bos_id(self): return 1
    def eos_id(self): return 2
    def pad_id(self): return 3
    def encode(self, text): return [int(x) for x in text.split()]


class PipelineTests(unittest.TestCase):
    def test_split_has_no_document_overlap(self):
        groups = read_documents(FIXTURE)
        self.assertEqual({k: len(v) for k, v in groups.items()},
                         {"train": 12, "validation": 3, "test": 3})
        with TemporaryDirectory() as work:
            data = Path(work) / "dup.jsonl"
            extra = {"id": "other", "split": "test", "text": groups["train"][0]}
            data.write_text(FIXTURE.read_text(encoding="utf-8") + json.dumps(extra), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_documents(data)

    def test_windows_shift_targets_pad_and_do_not_cross_documents(self):
        ds = TokenWindows(["4 5 6", "7"], FakeTokenizer(), 3)
        items = [(x.tolist(), y.tolist()) for x, y in ds]
        self.assertEqual(items, [
            ([1, 4, 5], [4, 5, 6]),
            ([6, 3, 3], [2, IGNORE, IGNORE]),
            ([1, 7, 3], [7, 2, IGNORE]),
        ])
        self.assertAlmostEqual(unigram_log_probs(ds, 8).exp().sum().item(), 1.0)

    def test_uploads_enter_train_only_once(self):
        with TemporaryDirectory() as work:
            uploads = Path(work)
            fresh = "यह वाक्य केवल अपलोड वाले परीक्षण में है।"
            (uploads / "one.txt").write_text(fresh, encoding="utf-8")
            (uploads / "same.txt").write_text(fresh + "\n", encoding="utf-8")
            (uploads / "heldout.txt").write_text(read_documents(FIXTURE)["test"][0], encoding="utf-8")
            output, count = snapshot(FIXTURE, uploads)
            records = [json.loads(line) for line in output.splitlines()]
            self.assertEqual(count, 1)
            self.assertEqual([r["split"] for r in records if r["text"] == fresh], ["train"])

    def test_causal_attention_does_not_see_future_tokens(self):
        import torch
        from model import HindiGPT
        torch.manual_seed(42)
        model = HindiGPT(vocab_size=16, d_model=16, num_heads=4, num_layers=2,
                         hidden_dim=32, seq_len=8).eval()
        with torch.inference_mode():
            a = model(torch.tensor([[1, 4, 5, 6]]))
            b = model(torch.tensor([[1, 4, 7, 8]]))
        torch.testing.assert_close(a[:, :2], b[:, :2])


if __name__ == "__main__":
    unittest.main()
