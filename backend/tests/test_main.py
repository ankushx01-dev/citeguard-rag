import unittest
from unittest.mock import patch

from app import main
from app.schemas import AskRequest


class AskRefusalTests(unittest.TestCase):
    def test_empty_search_result_skips_answer_generation(self) -> None:
        with (
            patch.object(main, "search", return_value=[]) as search,
            patch.object(main, "answer_question") as answer_question,
        ):
            response = main.ask(AskRequest(question="What is the capital of India?"))
            search.assert_called_once_with(
                "What is the capital of India?", limit=5, rerank_threshold=-5.0
            )
            answer_question.assert_not_called()

        self.assertEqual(
            response.answer,
            "I cannot find enough evidence in the uploaded documents to answer this question.",
        )
        self.assertEqual(response.citations, [])
        self.assertEqual(response.prompt_version, "v1.1")

    def test_normal_answer_includes_prompt_version(self) -> None:
        with (
            patch.object(main, "search", return_value=[{"text": "source"}]),
            patch.object(main, "answer_question", return_value=("answer", [])),
        ):
            response = main.ask(AskRequest(question="Question?"))

        self.assertEqual(response.answer, "answer")
        self.assertEqual(response.prompt_version, "v1.1")


if __name__ == "__main__":
    unittest.main()
