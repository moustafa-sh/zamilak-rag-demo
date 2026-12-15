"""Index and query the demo's original lessons."""

import argparse
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError
from dotenv import load_dotenv

from provider import OpenRouter, ProviderError

ROOT = Path(__file__).resolve().parent


class IndexNotReady(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    data_path: Path = ROOT / "data" / "lessons.json"
    index_path: Path = ROOT / ".chroma"
    api_key: str = field(default="", repr=False)
    embedding_model: str = "openai/text-embedding-3-small"
    answer_model: str = "openai/gpt-4o-mini"
    max_distance: float = 0.55

    @classmethod
    def from_env(cls):
        load_dotenv(ROOT / ".env")
        max_distance = float(os.getenv("DEMO_MAX_DISTANCE", "0.55"))
        if not 0 <= max_distance <= 2:
            raise ValueError("Set DEMO_MAX_DISTANCE to a number between 0 and 2.")
        return cls(
            api_key=os.getenv("DEMO_OPENROUTER_API_KEY", ""),
            embedding_model=os.getenv("DEMO_EMBEDDING_MODEL", cls.embedding_model),
            answer_model=os.getenv("DEMO_ANSWER_MODEL", cls.answer_model),
            max_distance=max_distance,
        )

    def make_provider(self):
        if not self.api_key.strip():
            raise ValueError("Set DEMO_OPENROUTER_API_KEY in the demo's .env file.")
        return OpenRouter(self.api_key, self.embedding_model, self.answer_model)


class LessonIndex:
    def __init__(self, settings: Settings):
        self.settings = settings
        lesson_bytes = settings.data_path.read_bytes()
        self.chunks = [
            {
                "id": f"{lesson['id']}:{section['id']}",
                "title": lesson["title"],
                "section": section["title"],
                "text": section["text"],
            }
            for lesson in json.loads(lesson_bytes)
            for section in lesson["sections"]
        ]
        chunk_ids = {chunk["id"] for chunk in self.chunks}
        if not chunk_ids or len(chunk_ids) != len(self.chunks):
            raise ValueError("Lesson sections must have unique IDs and the corpus cannot be empty.")

        fingerprint = hashlib.sha256(settings.embedding_model.encode() + b"\0" + lesson_bytes)
        self.name = f"lessons-v1-{fingerprint.hexdigest()[:24]}"
        self.client = chromadb.PersistentClient(
            path=str(settings.index_path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )

    def ready_collection(self):
        try:
            collection = self.client.get_collection(name=self.name, embedding_function=None)
        except NotFoundError:
            raise IndexNotReady from None
        if collection.count() != len(self.chunks):
            raise IndexNotReady
        return collection

    def build(self, provider: OpenRouter) -> tuple[int, bool]:
        collection = self.client.get_or_create_collection(
            name=self.name,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )
        if collection.count() == len(self.chunks):
            return len(self.chunks), False

        texts = [chunk["text"] for chunk in self.chunks]
        collection.upsert(
            ids=[chunk["id"] for chunk in self.chunks],
            documents=texts,
            embeddings=provider.embed(texts),
            metadatas=[{"title": chunk["title"], "section": chunk["section"]} for chunk in self.chunks],
        )
        return len(self.chunks), True

    def retrieve(self, question: str, top_k: int, provider: OpenRouter) -> list[dict]:
        collection = self.ready_collection()
        result = collection.query(
            query_embeddings=provider.embed([question]),
            n_results=min(top_k, len(self.chunks)),
            include=["documents", "metadatas", "distances"],
        )
        return [
            {"id": chunk_id, "title": metadata["title"], "section": metadata["section"], "text": text}
            for chunk_id, text, metadata, distance in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
            if distance <= self.settings.max_distance
        ]


def answer_question(index: LessonIndex, provider: OpenRouter, question: str, top_k: int) -> dict:
    passages = index.retrieve(question, top_k, provider)
    abstention = {"status": "insufficient_context", "answer": None, "sources": []}
    if not passages:
        return abstention

    result = provider.generate(question, passages)
    if not isinstance(result, dict) or "answer" not in result or "source_ids" not in result:
        raise ProviderError("Invalid answer format.")

    answer, source_ids = result["answer"], result["source_ids"]
    if answer is None and source_ids == []:
        return abstention

    by_id = {passage["id"]: passage for passage in passages}
    if (
        not isinstance(answer, str)
        or not answer.strip()
        or not isinstance(source_ids, list)
        or not source_ids
        or any(not isinstance(source_id, str) or source_id not in by_id for source_id in source_ids)
    ):
        raise ProviderError("The answer must cite retrieved passages.")
    return {
        "status": "answered",
        "answer": answer.strip(),
        "sources": [by_id[source_id] for source_id in dict.fromkeys(source_ids)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["index"])
    parser.parse_args()
    try:
        settings = Settings.from_env()
        provider = settings.make_provider()
        count, changed = LessonIndex(settings).build(provider)
    except (ValueError, ProviderError) as exc:
        parser.exit(1, f"{exc}\n")
    if changed:
        print(f"Indexed {count} lesson sections.")
    else:
        print(f"Index already contains {count} lesson sections.")


if __name__ == "__main__":
    main()
