"""FastAPI entry point for the TimeQA online pipeline."""

import os
import re
import sqlite3
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field

from chronos.artifacts import load_index
from chronos.ask_trace import TracedAnswer, project_trace
from chronos.embeddings import E5Encoder
from chronos.llm import DEFAULT_MODEL, Groq, ProviderError
from chronos.pipeline import Answer, ask
from chronos.retrieval import Hit, HybridRetriever
from chronos.temporal import Structured


class AskRequest(Structured):
    question: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    top_k: int = Field(default=5, ge=1, le=30)
    allow_partial_time: bool = True
    allow_unverified_answer: bool | None = None


def _error(code: str, status: int) -> JSONResponse:
    return JSONResponse({"error": {"code": code}}, status_code=status)


def create_app(
    directory: Path | None = None, *, api_key: str | None = None,
    api_keys: tuple[str, ...] = (),
    model: str = DEFAULT_MODEL, dev: bool = False, transport: httpx.BaseTransport | None = None,
) -> FastAPI:
    keys = tuple(key.strip() for key in (api_key or "", *api_keys) if key.strip())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.index_ready = False
        app.state.retriever = None
        app.state.groq = None
        if directory is not None:
            try:
                index = load_index(directory)
            except (OSError, ValueError, RuntimeError, KeyError, TypeError, sqlite3.DatabaseError):
                pass
            else:
                app.state.index_ready = True
                try:
                    app.state.retriever = HybridRetriever(E5Encoder(), index)
                except (OSError, RuntimeError, ValueError):
                    pass
        with httpx.Client(timeout=httpx.Timeout(30, connect=5), transport=transport) as client:
            if keys:
                app.state.groq = Groq(keys, client, model)
            yield

    app = FastAPI(title="CHRONOS", lifespan=lifespan)
    web = Path(__file__).with_name("web")
    app.mount("/assets", StaticFiles(directory=web / "assets"), name="web-assets")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(web / "index.html", media_type="text/html")

    @app.exception_handler(RequestValidationError)
    async def invalid_input(_request, _exc):
        return _error("INVALID_INPUT", 422)

    @app.exception_handler(ProviderError)
    async def provider_error(_request, exc):
        status = {"GROQ_TIMEOUT": 504, "GROQ_RATE_LIMIT": 429}.get(exc.code, 502)
        return _error(exc.code, status)

    @app.get("/health")
    def health():
        components = {
            "index": "ready" if app.state.index_ready else "unavailable",
            "encoder": "ready" if app.state.retriever is not None else "unavailable",
            "groq": "configured" if keys else "unconfigured",
        }
        ready = app.state.retriever is not None and bool(keys)
        return JSONResponse({"status": "ready" if ready else "not_ready", "components": components},
                            status_code=200 if ready else 503)

    def retrieval_error() -> JSONResponse | None:
        if not app.state.index_ready:
            return _error("INDEX_NOT_READY", 503)
        if app.state.retriever is None:
            return _error("ENCODER_NOT_READY", 503)
        return None

    def run_ask(request: AskRequest, *, detailed: bool = False):
        error = retrieval_error()
        if error is not None:
            return error
        if app.state.groq is None:
            return _error("GROQ_NOT_CONFIGURED", 503)
        unverified = request.allow_unverified_answer
        trace: dict | None = {} if detailed else None
        hits: list[Hit] | None = [] if detailed else None
        result = ask(app.state.retriever, app.state.groq, request.question.strip(), request.top_k,
                     allow_partial_time=request.allow_partial_time,
                     allow_unverified_answer=request.allow_partial_time if unverified is None else unverified,
                     trace=trace, ranked_hits=hits)
        if trace is not None and hits is not None:
            return TracedAnswer(result=result, trace=project_trace(result, trace, hits))
        return result

    @app.post("/api/v1/ask", response_model=Answer)
    def answer(request: AskRequest):
        return run_ask(request)

    @app.post("/api/v1/ask/trace", response_model=TracedAnswer)
    def traced_answer(request: AskRequest):
        return run_ask(request, detailed=True)

    if dev:
        @app.post("/api/v1/retrieve")
        def retrieve(request: AskRequest):
            error = retrieval_error()
            if error is not None:
                return error
            hits = app.state.retriever.retrieve(request.question.strip(), request.top_k)
            return {
                "retrieval_mode": "corpus_rag",
                "hits": [asdict(hit.rank) | {"retrieval_rank": idx, "source_url": hit.passage.source_url}
                         for idx, hit in enumerate(hits, 1)],
            }

    return app


def app_from_env() -> FastAPI:
    path = os.getenv("CHRONOS_INDEX_DIR")
    backups = sorted(
        (int(match[1]), name, value)
        for name, value in os.environ.items()
        if (match := re.fullmatch(r"GROQ_API_KEY_?([0-9]{1,9})", name))
    )
    return create_app(
        Path(path) if path else None,
        api_key=os.getenv("GROQ_API_KEY"),
        api_keys=tuple(value for _, _, value in backups),
        model=os.getenv("GROQ_MODEL", DEFAULT_MODEL),
        dev=os.getenv("CHRONOS_DEV") == "1",
    )
