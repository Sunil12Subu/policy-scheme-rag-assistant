"""HTTP API: POST /ask returns a cited answer, GET /health reports what is loaded.

Run: uv run uvicorn policy_rag.api.main:app --port 8000
Docs: http://localhost:8000/docs
"""

import json
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from policy_rag.config import Settings
from policy_rag.generation.llm import LLMError
from policy_rag.pipeline import Pipeline, load_pipeline

log = logging.getLogger("policy_rag.api")


class SkipHealthChecks(logging.Filter):
    # Docker calls /health every 30 s; those lines would bury the real requests.
    def filter(self, record: logging.LogRecord) -> bool:
        return "/health" not in record.getMessage()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class CitationOut(BaseModel):
    doc_id: str | None
    page: int | None
    quote: str
    verified: bool


class SourceOut(BaseModel):
    doc_id: str
    page: int
    text: str


class AskResponse(BaseModel):
    request_id: str
    answer_found: bool
    answer: str
    citations: list[CitationOut]
    sources: list[SourceOut]
    seconds: dict[str, float]
    input_tokens: int
    output_tokens: int
    cost_usd: float


def create_app(pipeline: Pipeline | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Models take ~15-25 s to load, so load once at startup, not per request.
        app.state.pipeline = pipeline or load_pipeline(settings)
        yield

    app = FastAPI(title="Policy & Scheme Assistant", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "llm": settings.llm_model, "prompt": settings.prompt_version}

    # A plain `def`, not `async def`: FastAPI runs it in a worker thread, so a slow
    # search or Claude call does not block other requests.
    @app.post("/ask")
    def ask(request: AskRequest) -> AskResponse:
        request_id = uuid.uuid4().hex[:12]
        try:
            result = app.state.pipeline.ask(request.question.strip())
        except LLMError as e:
            log.warning(json.dumps({"request_id": request_id, "error": str(e)}))
            raise HTTPException(502, "The answer service is unavailable. Please try again.") from e

        # Questions can contain personal details (income, family situation), so only
        # metadata is logged, never the question or the answer text.
        log.info(
            json.dumps(
                {
                    "request_id": request_id,
                    "question_chars": len(request.question),
                    "answer_found": result.answer_found,
                    "citations": len(result.citations),
                    "verified": sum(c.verified for c in result.citations),
                    "seconds": {k: round(v, 3) for k, v in result.seconds.items()},
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "cost_usd": round(result.cost_usd, 6),
                }
            )
        )
        return AskResponse(
            request_id=request_id,
            answer_found=result.answer_found,
            answer=result.answer,
            citations=[
                CitationOut(doc_id=c.doc_id, page=c.page, quote=c.quote, verified=c.verified)
                for c in result.citations
            ],
            sources=[SourceOut(doc_id=c.doc_id, page=c.page, text=c.text) for c in result.chunks],
            seconds=result.seconds,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cost_usd=result.cost_usd,
        )

    return app


# Our own logs at INFO; libraries (httpx, Hugging Face downloads) only when something goes wrong.
logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logging.getLogger("policy_rag").setLevel(logging.INFO)
logging.getLogger("uvicorn.access").addFilter(SkipHealthChecks())
app = create_app()
