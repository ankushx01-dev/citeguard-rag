import unittest
from unittest.mock import patch

from app import main
from app.schemas import AskRequest


class AskRefusalTests(unittest.TestCase):
    def test_empty_search_result_skips_answer_generation(self) -> None:
        with (
            patch.object(main, "search", return_value=[]),
            patch.object(main, "answer_question") as answer_question,
        ):
            response = main.ask(AskRequest(question="What is the capital of India?"))

        self.assertEqual(
            response.answer,
            "I could not find relevant information in the uploaded PDFs.",
        )
        self.assertEqual(response.citations, [])
        answer_question.assert_not_called()


if __name__ == "__main__":
    unittest.main()
