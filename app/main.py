from __future__ import annotations

from fastapi import FastAPI, Query

from .models import CandidateCreateDTO, SearchResponse
from .process_query import find_candidates
from .process_new_candidate import process_new_candidate

app = FastAPI(title="Vetorial Search API", version="0.1.0")


@app.get("/search", response_model=SearchResponse)
async def search_candidates(query: str = Query(..., min_length=2)) -> SearchResponse:
	payload = find_candidates(query)
	return SearchResponse(**payload)


@app.post("/candidate")
async def create_candidate(candidate: CandidateCreateDTO) -> dict[str, str]:
	return process_new_candidate(candidate)
