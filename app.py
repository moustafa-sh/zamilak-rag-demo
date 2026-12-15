from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from provider import OpenRouter, ProviderError
from rag import IndexNotReady, LessonIndex, Settings, answer_question


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=600)]
    top_k: int = Field(default=3, ge=1, le=5, strict=True)


class Source(BaseModel):
    id: str
    title: str
    section: str
    text: str


class Answer(BaseModel):
    status: Literal["answered", "insufficient_context"]
    answer: str | None
    sources: list[Source]


def create_app(settings: Settings | None = None, provider: OpenRouter | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    provider = provider or settings.make_provider()
    index = LessonIndex(settings)
    app = FastAPI(title="Zamilak RAG Demo")

    @app.get("/health")
    def health():
        try:
            index.ready_collection()
        except IndexNotReady:
            return {"status": "index_missing"}
        return {"status": "ready"}

    @app.post("/ask", response_model=Answer)
    def ask(request: AskRequest):
        try:
            return answer_question(index, provider, request.question, request.top_k)
        except IndexNotReady:
            raise HTTPException(503, "Index is missing or incomplete. Run python -m rag index.") from None
        except ProviderError:
            raise HTTPException(502, "The AI service could not complete the request.") from None

    return app
