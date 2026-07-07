import os
import math
import asyncio
from typing import List

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
EMBED_MODEL = "text-embedding-3-small"

app = FastAPI()


class RankRequest(BaseModel):
    query_id: str | None = None
    query: str
    candidates: List[str]


async def get_embeddings(texts: List[str]) -> List[List[float]]:
    if not OPENAI_API_KEY:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not configured on server")

    url = f"{OPENAI_BASE_URL.rstrip('/')}/embeddings"
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": EMBED_MODEL,
        "input": texts,
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(url, json=payload, headers=headers)
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Embedding API error: {resp.status_code} {resp.text}")
        data = resp.json()

    # Preserve order via the "index" field returned by the API
    items = sorted(data["data"], key=lambda d: d["index"])
    return [item["embedding"] for item in items]


def cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


@app.post("/rank")
async def rank(req: RankRequest):
    if not req.candidates:
        raise HTTPException(status_code=400, detail="candidates must be a non-empty list")

    # Embed query + all candidates in a single batched call to minimize latency/cost
    all_texts = [req.query] + req.candidates
    embeddings = await get_embeddings(all_texts)

    query_emb = embeddings[0]
    candidate_embs = embeddings[1:]

    scored = [
        (idx, cosine_similarity(query_emb, emb))
        for idx, emb in enumerate(candidate_embs)
    ]
    scored.sort(key=lambda x: x[1], reverse=True)

    top3 = [idx for idx, _score in scored[:3]]

    return {"ranking": top3}


@app.get("/")
async def health():
    return {"status": "ok"}