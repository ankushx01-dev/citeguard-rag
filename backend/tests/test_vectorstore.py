import unittest
from unittest.mock import patch

from app import vectorstore


class FakeCollection:
    def __init__(self) -> None:
        self.ids = [f"semantic-{index}" for index in range(15)] + ["keyword-only"]
        self.documents = [
            f"Context about topic {index}" for index in range(15)
        ] + ["The rare term cobalt appears in this exact passage."]
        self.metadatas = [
            {"filename": f"doc-{index}.pdf", "page": index + 1}
            for index in range(15)
        ] + [{"filename": "exact.pdf", "page": 7}]
        self.query_arguments: tuple[list[list[float]], int, list[str]] | None = None

    def get(self, *, include: list[str]) -> dict[str, list]:
        self.asserted_get_include = include
        return {
            "ids": self.ids,
            "documents": self.documents,
            "metadatas": self.metadatas,
        }

    def query(
        self, *, query_embeddings: list[list[float]], n_results: int, include: list[str]
    ) -> dict[str, list[list[str]]]:
        self.query_arguments = (query_embeddings, n_results, include)
        return {"ids": [self.ids[:n_results]]}


class FakeClient:
    def __init__(self, collection: FakeCollection) -> None:
        self.collection = collection

    def get_or_create_collection(self, name: str) -> FakeCollection:
        self.collection_name = name
        return self.collection


class HybridSearchTests(unittest.TestCase):
    def test_search_merges_vector_results_with_exact_keyword_matches(self) -> None:
        collection = FakeCollection()
        client = FakeClient(collection)
        with (
            patch.object(vectorstore, "_client", return_value=client),
            patch.object(vectorstore, "_embed", return_value=[[0.0, 1.0]]),
            patch.object(
                vectorstore,
                "rerank",
                side_effect=lambda *args: args[1][:args[2]],
            ) as rerank,
        ):
            results = vectorstore.search(
                "cobalt", limit=15, rerank_threshold=0.3
            )

        self.assertEqual(len(results), 15)
        rerank.assert_called_once()
        self.assertEqual(rerank.call_args.args[0], "cobalt")
        self.assertEqual(len(rerank.call_args.args[1]), 15)
        self.assertEqual(rerank.call_args.args[2], 15)
        self.assertEqual(rerank.call_args.args[3], 0.3)
        self.assertEqual(client.collection_name, vectorstore.COLLECTION_NAME)
        self.assertEqual(collection.asserted_get_include, ["documents", "metadatas"])
        self.assertEqual(
            collection.query_arguments, ([[0.0, 1.0]], 15, ["documents", "metadatas"])
        )
        self.assertIn(
            "The rare term cobalt appears in this exact passage.",
            [result["text"] for result in results],
        )
        self.assertTrue(any("topic 0" in result["text"] for result in results))

    def test_search_returns_empty_for_non_positive_limit(self) -> None:
        with patch.object(vectorstore, "_client") as client:
            self.assertEqual(vectorstore.search("anything", limit=0), [])
            self.assertEqual(
                vectorstore.search("anything", candidate_limit=0), []
            )
        client.assert_not_called()

    def test_search_reranks_candidates_before_returning_default_top_five(self) -> None:
        collection = FakeCollection()
        client = FakeClient(collection)
        with (
            patch.object(vectorstore, "_client", return_value=client),
            patch.object(vectorstore, "_embed", return_value=[[0.0, 1.0]]),
            patch.object(
                vectorstore,
                "rerank",
                side_effect=lambda *args: args[1][:args[2]],
            ) as rerank,
        ):
            results = vectorstore.search("cobalt")

        self.assertEqual(len(results), 5)
        self.assertEqual(len(rerank.call_args.args[1]), 15)
        self.assertEqual(rerank.call_args.args[2], 5)


if __name__ == "__main__":
    unittest.main()
