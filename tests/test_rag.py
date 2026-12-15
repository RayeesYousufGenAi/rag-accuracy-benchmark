import unittest

from rag_bench.metrics import ndcg_at_k, recall_at_k, reciprocal_rank


class TestRagBenchmark(unittest.TestCase):
    def test_retrieval_metrics(self):
        retrieved = ["doc-2", "doc-1", "doc-5", "doc-3"]
        relevant = {"doc-1", "doc-3"}
        self.assertEqual(recall_at_k(retrieved, relevant, 2), 0.5)
        self.assertEqual(reciprocal_rank(retrieved, relevant), 0.5)
        self.assertGreater(ndcg_at_k(retrieved, relevant, 4), 0.65)


if __name__ == "__main__":
    unittest.main()
