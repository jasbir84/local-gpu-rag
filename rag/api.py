"""FastAPI service.  Run: uvicorn rag.api:app --port 8000

Identity is taken from headers for local testing (X-User, X-Groups: "engineering,finance").
Replace with real SSO (Keycloak/OIDC) before sharing the service.
"""
from typing import Literal

from fastapi import FastAPI, Header
from pydantic import BaseModel, Field

from .query import ask, compare, to_dict

app = FastAPI(title="GPU Architecture RAG (local)")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[dict] = []
    check_grounding: bool = True
    vendor: Literal["nvidia", "amd"] | None = None
    segment: Literal["datacenter", "consumer"] | None = None


class CompareRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[dict] = []
    check_grounding: bool = True
    segment: Literal["datacenter", "consumer"] | None = None


def _groups(h: str) -> list[str]:
    return [g.strip() for g in h.split(",") if g.strip()]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask_endpoint(req: AskRequest, x_user: str = Header("anonymous"), x_groups: str = Header("")):
    return to_dict(ask(req.question, user=x_user, groups=_groups(x_groups), history=req.history,
                       check_grounding=req.check_grounding, vendor=req.vendor, segment=req.segment))


@app.post("/compare")
def compare_endpoint(req: CompareRequest, x_user: str = Header("anonymous"), x_groups: str = Header("")):
    return to_dict(compare(req.question, user=x_user, groups=_groups(x_groups), history=req.history,
                           check_grounding=req.check_grounding, segment=req.segment))
