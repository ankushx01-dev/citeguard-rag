import unittest
from unittest.mock import patch

from app import reranker


class FakeCrossEncoder:
    def __init__(self, scores: list[float] | None = None) -> None:
        self.pairs: list[tuple[str, str]] = []
        self.scores = scores if scores is not None else [0.1, 0.9, 0.5]

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.pairs = pairs
        return self.scores


class RerankerTests(unittest.TestCase):
    def test_rerank_sorts_by_score_and_limits_results(self) -> None:
        model = FakeCrossEncoder()
        candidates = [
            {"text": "first"},
            {"text": "second"},
            {"text": "third"},
        ]

        with patch.object(reranker, "_model", return_value=model):
            results = reranker.rerank(
                "question", candidates, limit=2, score_threshold=0.3
            )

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

    def test_rerank_filters_scores_below_threshold_including_boundary(self) -> None:
        model = FakeCrossEncoder(scores=[0.1, 0.29, 0.3])
        candidates = [
            {"text": "low"},
            {"text": "below boundary"},
            {"text": "at boundary"},
        ]

        with patch.object(reranker, "_model", return_value=model):
            results = reranker.rerank(
                "question", candidates, score_threshold=0.3
            )

        self.assertEqual(results, [candidates[2]])


if __name__ == "__main__":
    unittest.main()
