import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from openai import OpenAI

from app import create_app
from provider import OpenRouter
from rag import LessonIndex, Settings


class DemoTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.settings = Settings(index_path=Path(directory) / "chroma")
        self.calls = []
        self.answer = {"answer": "The spring constant was 50 N/m.", "source_ids": ["spring:measurements"]}
        self.provider = OpenRouter("test-placeholder", self.settings.embedding_model, self.settings.answer_model)
        client = self.enterContext(
            OpenAI(
                api_key="test-placeholder",
                base_url="https://openrouter.ai/api/v1",
                max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(self.handle_request)),
            )
        )
        self.enterContext(patch.object(self.provider, "client", client))
        self.index = LessonIndex(self.settings)
        self.web = self.enterContext(TestClient(create_app(self.settings, self.provider)))

    def handle_request(self, request):
        payload = json.loads(request.content)
        self.calls.append((request.url.path, payload))
        if request.url.path == "/api/v1/embeddings":
            self.assertEqual(payload["model"], self.settings.embedding_model)
            self.assertEqual(payload["encoding_format"], "float")
            if "Provider timeout" in payload["input"]:
                raise httpx.ReadTimeout("Test timeout")
            data = [
                {"index": position, "embedding": self.vector(text)}
                for position, text in enumerate(payload["input"])
            ]
            return httpx.Response(200, json={"data": list(reversed(data))})
        self.assertEqual(request.url.path, "/api/v1/chat/completions")
        self.assertEqual(payload["model"], self.settings.answer_model)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(self.answer)}}]}
        )

    @staticmethod
    def vector(text):
        words = text.lower()
        if "spring" in words:
            return [1.0, 0.0, 0.0]
        if "tile" in words:
            return [0.0, 1.0, 0.0]
        if "dye" in words:
            return [0.0, 0.0, 1.0]
        return [-1.0, -1.0, -1.0]

    def test_index_reopens_and_skips_reembedding_unchanged_corpus(self):
        self.assertEqual(self.index.build(self.provider), (6, True))
        reopened = LessonIndex(self.settings)
        self.assertEqual(reopened.build(self.provider), (6, False))
        self.assertEqual(reopened.ready_collection().count(), 6)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.web.get("/health").json(), {"status": "ready"})

    def test_embedding_model_change_requires_a_new_index(self):
        self.index.build(self.provider)
        changed = replace(self.settings, embedding_model="demo/other-embedding-model")
        with TestClient(create_app(changed, self.provider)) as web:
            self.assertEqual(web.get("/health").json(), {"status": "index_missing"})
        self.assertEqual(len(self.calls), 1)

    def test_ask_generates_answer_with_exact_retrieved_source(self):
        self.index.build(self.provider)
        response = self.web.post("/ask", json={"question": "What spring constant did the class measure?"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "answered")
        self.assertEqual(data["answer"], self.answer["answer"])
        self.assertEqual([source["id"] for source in data["sources"]], ["spring:measurements"])
        self.assertEqual(data["sources"][0], self.index.chunks[0])
        prompt = json.loads(self.calls[-1][1]["messages"][1]["content"])
        self.assertEqual({chunk["id"] for chunk in prompt["passages"]}, {"spring:measurements", "spring:limits"})
        self.assertEqual([route for route, _ in self.calls], [
            "/api/v1/embeddings", "/api/v1/embeddings", "/api/v1/chat/completions",
        ])

    def test_unknown_question_abstains_without_calling_generator(self):
        self.index.build(self.provider)
        response = self.web.post("/ask", json={"question": "Who won a submarine race?"})
        self.assertEqual(response.json(), {"status": "insufficient_context", "answer": None, "sources": []})
        self.assertEqual(len(self.calls), 2)

    def test_model_can_abstain_after_retrieval(self):
        self.index.build(self.provider)
        self.answer = {"answer": None, "source_ids": []}
        response = self.web.post("/ask", json={"question": "Who bought the spring?"})
        self.assertEqual(response.json(), {"status": "insufficient_context", "answer": None, "sources": []})
        self.assertEqual(len(self.calls), 3)

    def test_rejects_citation_from_outside_retrieved_results(self):
        self.index.build(self.provider)
        self.answer["source_ids"] = ["tiles:counting"]
        response = self.web.post("/ask", json={"question": "How far did the spring stretch?"})
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("tiles:counting", response.text)

    def test_reports_missing_index_without_making_model_requests(self):
        self.assertEqual(self.web.get("/health").json(), {"status": "index_missing"})
        response = self.web.post("/ask", json={"question": "How far did the spring stretch?"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.calls, [])

    def test_provider_timeout_returns_generic_error(self):
        self.index.build(self.provider)
        response = self.web.post("/ask", json={"question": "Provider timeout"})
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("Test timeout", response.text)

    def test_invalid_inputs_are_rejected_before_retrieval(self):
        for payload in [
            {"question": "   "},
            {"question": "x" * 601},
            {"question": "What is a spring?", "top_k": 6},
            {"question": "What is a spring?", "top_k": "2"},
        ]:
            with self.subTest(payload=payload):
                self.assertEqual(self.web.post("/ask", json=payload).status_code, 422)
        self.assertEqual(self.calls, [])
