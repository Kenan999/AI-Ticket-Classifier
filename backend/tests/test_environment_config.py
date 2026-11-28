"""Regression tests for the one-file developer environment contract."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.environment_config import (
    ENV_PATH, PROJECT_ROOT, apply_project_env, project_settings, read_project_env,
)


class ProjectEnvironmentTests(unittest.TestCase):
    def test_only_one_backend_env_path(self):
        self.assertEqual(ENV_PATH, PROJECT_ROOT / "backend" / ".env")
        self.assertEqual((PROJECT_ROOT / "backend" / ".env.example").exists(), True)
        self.assertEqual((PROJECT_ROOT / "backend/llms/models.json").exists(), True)

    def test_allowlist_quoting_and_embedded_equals(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text(
                "# comment\nOPENAI_API_KEY='secret=with#symbols'\n"
                'export GEMINI_API_KEY="gemini=token"\n'
                "CUSTOM_UNSAFE_VARIABLE=ignored\n"
                "LOCAL_LLM_PORT=19000\n",
                encoding="utf-8",
            )
            self.assertEqual(
                read_project_env(path),
                {
                    "OPENAI_API_KEY": "secret=with#symbols",
                    "GEMINI_API_KEY": "gemini=token",
                    "LOCAL_LLM_PORT": "19000",
                },
            )

    def test_explicit_process_env_overrides_root_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("GEMINI_API_KEY=file-key\nLOCAL_LLM_PORT=19000\n")
            self.assertEqual(
                project_settings(
                    path, environ={"GEMINI_API_KEY": "runtime-key"}, keys={"GEMINI_API_KEY", "LOCAL_LLM_PORT"}
                ),
                {"GEMINI_API_KEY": "runtime-key", "LOCAL_LLM_PORT": "19000"},
            )

    def test_apply_is_idempotent_and_does_not_override(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("OPENAI_MODEL=gpt-4.1\nLOCAL_LLM_PORT=19000\n")
            with patch.dict(os.environ, {"OPENAI_MODEL": "already-set"}, clear=True):
                apply_project_env(path)
                apply_project_env(path)
                self.assertEqual(os.environ["OPENAI_MODEL"], "already-set")
                self.assertEqual(os.environ["LOCAL_LLM_PORT"], "19000")

    def test_empty_api_key_placeholder_does_not_pollute_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("OPENAI_API_KEY=\nGEMINI_API_KEY=\n")
            with patch.dict(os.environ, {}, clear=True):
                apply_project_env(path)
                self.assertNotIn("OPENAI_API_KEY", os.environ)
                self.assertNotIn("GEMINI_API_KEY", os.environ)

    def test_evaluation_uses_same_loader_with_model_defaults(self):
        from backend.evaluation.evaluate import load_env
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("OPENAI_API_KEY=file-key\nGEMINI_MODEL=gemini-3.1-flash-lite\n")
            with patch.dict(os.environ, {"OPENAI_API_KEY": "runtime-key"}, clear=True):
                values = load_env(path)
                self.assertEqual(values["OPENAI_API_KEY"], "runtime-key")
                self.assertEqual(values["GEMINI_MODEL"], "gemini-3.1-flash-lite")
                self.assertIn("LOCAL_LLM_MODEL", values)


if __name__ == "__main__":
    unittest.main()
