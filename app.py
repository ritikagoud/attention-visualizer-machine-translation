"""FastAPI server: serves the visualizer page and a /api/translate endpoint."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from inference import Translator

ROOT = Path(__file__).parent
CHECKPOINT = Path(os.getenv("CHECKPOINT", ROOT / "checkpoints" / "nmt.pt"))

app = FastAPI(title="Attention Visualizer API")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=200)


@lru_cache(maxsize=1)
def get_translator() -> Translator:
    return Translator(CHECKPOINT)


@app.on_event("startup")
def warm_up() -> None:
    get_translator()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/health")
def health() -> dict:
    t = get_translator()
    return {"status": "ok", "heads": t.cfg.num_heads,
            "vocab": {"en": len(t.src_vocab), "fr": len(t.tgt_vocab)}}


@app.post("/api/translate")
def translate(req: TranslateRequest) -> dict:
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="Enter an English sentence to translate.")
    return get_translator().translate(req.text)
