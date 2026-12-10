import math
from types import SimpleNamespace
import unittest

from quality_corpus import Deduplicator, build


class QualityTests(unittest.TestCase):
    def test_exact_and_near_duplicates_are_rejected(self):
        d = Deduplicator()
        text = "हिंदी के इस पाठ में कई सामान्य छोटे शब्द शामिल हैं"
        self.assertTrue(d.add(text))
        self.assertFalse(d.add("  " + text + "  "))
        self.assertFalse(d.add(text + " आज"))
        self.assertTrue(d.add("भारत में कई नदियाँ और पुराने नगर हैं"))

    def test_split_counts_and_ids_are_disjoint(self):
        texts = [
            "किसान सुबह खेत में बीज बोता है। सूर्य निकलते ही पक्षी अपने घोंसलों से उड़ जाते हैं और खेतों में दिन भर काम चलता है।",
            "बच्चे नदी के किनारे खेलते हैं। बारिश का पानी गहरे तालाब में भर गया और गाँव के लोगों ने नए पुल के निर्माण की योजना बनाई।",
            "मंदिर के सामने बड़ी सी दुकान खुली। वहाँ रखे पुराने खिलौनों और रंगीन कपड़ों को देखने दूर शहर से कई यात्री आ गए।",
        ]
        rows = [{"id": str(i), "text": text + " " + text} for i, text in enumerate(texts)]
        docs, _ = build(rows, (1, 1, 1), 500, 0.8, 2027)
        self.assertEqual(len({d["id"] for d in docs}), 3)
        self.assertEqual({d["split"] for d in docs}, {"train", "validation", "test"})
        self.assertEqual(docs, build(rows, (1, 1, 1), 500, 0.8, 2027)[0])

    def test_bigram_scores_only_next_token_transitions(self):
        from quality_baseline import evaluate
        train = SimpleNamespace(examples=[[1, 2, 3], [1, 2]])
        test = SimpleNamespace(examples=[[1, 2]])
        result = evaluate(train, test, vocab_size=4)
        # P(2)=(2+1)/(3+4); P(2|1)=(2+10*P(2))/(2+10).
        self.assertEqual(result["test_tokens"], 1)
        self.assertTrue(math.isclose(result["test_perplexity"], 12 / (2 + 30/7)))



if __name__ == "__main__":
    unittest.main()
