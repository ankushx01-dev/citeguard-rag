import unittest
from unittest.mock import patch

from app import reranker


class FakeCrossEncoder:
    def __init__(self) -> None:
        self.pairs: list[tuple[str, str]] = []

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.pairs = pairs
        return [0.1, 0.9, 0.5]


class RerankerTests(unittest.TestCase):
    def test_rerank_sorts_by_score_and_limits_results(self) -> None:
        model = FakeCrossEncoder()
        candidates = [
            {"text": "first"},
            {"text": "second"},
            {"text": "third"},
        ]

        with patch.object(reranker, "_model", return_value=model):
            results = reranker.rerank("question", candidates, limit=2)

        self.assertEqual(results, [candidates[1], candidates[2]])
        self.assertEqual(
            model.pairs,
            [
                ("question", "first"),
                ("question", "second"),
                ("question", "third"),
            ],
        )

    def test_rerank_returns_empty_without_loading_model_when_no_results(self) -> None:
        with patch.object(reranker, "_model") as model:
            self.assertEqual(reranker.rerank("question", [], limit=5), [])
            self.assertEqual(
                reranker.rerank("question", [{"text": "candidate"}], limit=0),
                [],
            )
        model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
