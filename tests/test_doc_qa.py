"""Unit and integration tests for TXON_02 Document Search & Q&A."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import doc_qa


class DocumentQATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.docs_dir = Path(__file__).resolve().parents[1] / "documents"
        cls.chunks = doc_qa.load_documents(cls.docs_dir, split_mode="paragraphs")

    def test_load_documents_splits_paragraphs_and_lines(self) -> None:
        self.assertGreaterEqual(len(self.chunks), 8)
        line_chunks = doc_qa.load_documents(self.docs_dir, split_mode="lines")
        self.assertGreaterEqual(len(line_chunks), len(self.chunks))

    def test_load_documents_missing_dir_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            doc_qa.load_documents("non_existent_docs_dir")

    def test_tfidf_and_keyword_locate_relevant_paragraph(self) -> None:
        for method in ("tfidf", "keyword", "hybrid"):
            matches = doc_qa.search_chunks(
                "What encryption standard protects uploaded documents?",
                self.chunks,
                top_k=2,
                method=method,
            )
            self.assertTrue(matches, f"Expected matches for method={method}")
            self.assertEqual(matches[0].chunk.doc_name, "03_security_privacy_policy.txt")
            self.assertIn("AES-256", matches[0].chunk.text)

    def test_out_of_domain_question_returns_not_found(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            result = doc_qa.answer_question(
                "Who won the 1998 FIFA World Cup final?",
                self.chunks,
                provider="local",
            )
        self.assertEqual(result.matches, ())
        self.assertEqual(result.answer, doc_qa.NOT_FOUND_RESPONSE)

    def test_local_answer_stays_focused_on_primary_source(self) -> None:
        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "", "HF_TOKEN": "", "HUGGINGFACEHUB_API_TOKEN": ""},
        ):
            result = doc_qa.answer_question(
                "What encryption standard protects uploaded documents?",
                self.chunks,
                provider="local",
            )
        self.assertIn("AES-256", result.answer)
        self.assertIn("[03_security_privacy_policy.txt]", result.answer)
        self.assertNotIn("04_internship_faq.txt", result.answer)

    def test_build_qa_messages_enforces_strict_context_grounding(self) -> None:
        matches = doc_qa.search_chunks("API rate limit", self.chunks, top_k=1)
        messages = doc_qa.build_qa_messages("What is the API rate limit?", matches)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("STRICTLY", messages[0]["content"])
        self.assertIn("120 requests per minute", messages[1]["content"])

    @patch("doc_qa.requests.post")
    def test_answer_question_openai_passes_context_and_question(
        self, mock_post: MagicMock
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "The default rate limit is 120 requests per minute [02_engineering_handbook.txt]."
                    }
                }
            ]
        }
        mock_post.return_value = mock_resp

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=True):
            result = doc_qa.answer_question(
                "What is the default API rate limit?",
                self.chunks,
                provider="openai",
            )

        self.assertIn("120 requests per minute", result.answer)
        payload = mock_post.call_args.kwargs["json"]
        self.assertIn("02_engineering_handbook.txt", payload["messages"][1]["content"])

    @patch("huggingface_hub.InferenceClient")
    def test_answer_question_huggingface(self, mock_client_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.chat_completion.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Repositories follow TXON_task-no [04_internship_faq.txt]."
                    )
                )
            ]
        )
        mock_client_cls.return_value = mock_client

        with patch.dict(os.environ, {"HF_TOKEN": "hf_test"}, clear=True):
            result = doc_qa.answer_question(
                "How should GitHub repositories be named?",
                self.chunks,
                provider="huggingface",
            )

        self.assertIn("TXON_task-no", result.answer)

    def test_cli_single_question_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            doc_file = Path(tmpdir) / "policy.txt"
            doc_file.write_text(
                "All interns submit code weekly.\n\nRefunds are processed within 5 business days.",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                code = doc_qa.main(
                    [
                        "--docs-dir",
                        tmpdir,
                        "--question",
                        "How many days do refunds take?",
                        "--provider",
                        "local",
                    ]
                )
            self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
