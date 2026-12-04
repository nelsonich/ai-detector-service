"""HTTP API. Stateless: a request is scored and forgotten, nothing is written anywhere."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from detector.analyzer import Analyzer
from detector.model import DEFAULT_PATH, Model

MAX_CODE_CHARS = 200_000
DEMO_PAGE = Path(__file__).parent / "static" / "demo.html"


class AnalyzeRequest(BaseModel):
    """One submission to judge."""

    model_config = ConfigDict(extra="forbid")

    language: str = Field(min_length=1, max_length=32, examples=["javascript"])
    code: str = Field(max_length=MAX_CODE_CHARS)
    task_id: str | None = Field(default=None, max_length=200)
    task_text: str | None = Field(
        default=None, max_length=MAX_CODE_CHARS,
        description="Not used by the current model; accepted so that clients need not "
                    "change when a later model starts using the task.")


class Reason(BaseModel):
    """A feature that pushed the score towards AI."""

    feature: str
    text: str
    value: float
    typical_human: float


class AnalyzeResponse(BaseModel):
    """The verdict. ``probability`` is null when ``supported`` is false.

    ``threshold`` belongs to the language; it is null for a language the model does not cover.
    """

    supported: bool
    unsupported_reason: str | None
    probability: float | None
    flagged: bool
    threshold: float | None
    reasons: list[Reason]
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once, before the first request."""
    app.state.analyzer = Analyzer(Model.load(DEFAULT_PATH))
    yield


def check_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    """Require the ``X-API-Key`` header when the ``API_KEY`` variable is set."""
    expected = os.environ.get("API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


app = FastAPI(title="AI code detector", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict:
    """Report the loaded model, its languages and the threshold of each."""
    model = request.app.state.analyzer.model
    return {"status": "ok", "model_version": model.version, "languages": model.languages,
            "thresholds": model.thresholds}


@app.post("/v1/analyze", dependencies=[Depends(check_api_key)])
def analyze(body: AnalyzeRequest, request: Request) -> AnalyzeResponse:
    """Estimate how likely the code was written by AI."""
    verdict = request.app.state.analyzer.analyze(body.code, body.language.lower())
    return AnalyzeResponse(**verdict)


@app.get("/", include_in_schema=False)
def demo() -> FileResponse:
    """Serve a one-page form for trying the API by hand."""
    return FileResponse(DEMO_PAGE)
