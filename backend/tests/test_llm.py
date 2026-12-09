import unittest
from unittest.mock import patch

from app import llm


class FakeOllamaClient:
    def __init__(self) -> None:
        self.chat_arguments: dict = {}

    def chat(self, **kwargs: dict) -> dict:
        self.chat_arguments = kwargs
        return {"message": {"content": "Answer [1]."}}


class AnswerQuestionConfigTests(unittest.TestCase):
    def test_answer_question_uses_yaml_prompt_settings(self) -> None:
        prompt_config = {
            "model": "configured-model",
            "temperature": 0.0,
            "system_prompt": "Configured system prompt.",
        }
        client = FakeOllamaClient()
        context = [{"filename": "guide.pdf", "page": 2, "text": "Source text."}]

        with (
            patch.object(llm, "load_prompt_config", return_value=prompt_config),
            patch.object(llm.ollama, "Client", return_value=client),
        ):
            answer, citations = llm.answer_question("Question?", context)

        self.assertEqual(answer, "Answer [1].")
        self.assertEqual(len(citations), 1)
        self.assertEqual(client.chat_arguments["model"], "configured-model")
        self.assertEqual(
            client.chat_arguments["messages"][0]["content"],
            "Configured system prompt.",
        )
        self.assertEqual(client.chat_arguments["options"], {"temperature": 0.0})


if __name__ == "__main__":
    unittest.main()
