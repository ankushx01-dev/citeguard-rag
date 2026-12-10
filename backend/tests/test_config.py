import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import config


class PromptConfigTests(unittest.TestCase):
    def test_load_prompt_config_reads_versioned_yaml(self) -> None:
        prompt_config = config.load_prompt_config()

        self.assertEqual(prompt_config["version"], "v1.1")
        self.assertEqual(prompt_config["model"], "llama3.2:3b")
        self.assertEqual(prompt_config["rerank_threshold"], -5.0)
        self.assertEqual(prompt_config["top_k"], 5)

    def test_load_prompt_config_rejects_missing_required_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "prompts.yaml"
            config_path.write_text("version: v1.0\n", encoding="utf-8")
            with patch.object(config, "PROMPT_CONFIG_PATH", config_path):
                with self.assertRaisesRegex(ValueError, "missing required keys"):
                    config.load_prompt_config()


if __name__ == "__main__":
    unittest.main()
