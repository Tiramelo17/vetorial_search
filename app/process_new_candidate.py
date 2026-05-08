from __future__ import annotations

import os
from typing import Any
from pipe import map
import uuid

import psycopg

from .models import CandidateCreateDTO
from .build_candidate_embeddings import (
	Candidate,
	Experience,
	build_embeddings,
	save_embeddings_to_db,
)


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_DB_URL = "postgresql://postgres:postgres@localhost:5432/vetorial_search"

_model: SentenceTransformer | None = None


def _to_candidate(payload: CandidateCreateDTO) -> Candidate:
	return Candidate(
		id=str(uuid.uuid4()),
		name=payload.name,
		profile_description=payload.profile_description,
		experiences=load_experiences(payload.model_dump()["experiences"]),
	)

def load_experiences(experiences: str) -> list[Experience]:
	return list(
		experiences
		| map(lambda xp: 
					Experience(
					job_title=xp["job_title"],
					job_description=xp["job_description"]
				))
	)


def get_model(model_name: str) -> SentenceTransformer:
	global _model
	if _model is None:
		_model = SentenceTransformer(model_name)
	return _model


def get_db_url() -> str:
	return os.getenv("VETORIAL_SEARCH_DB_URL", DEFAULT_DB_URL)


def process_new_candidate(
	payload: CandidateCreateDTO,
) -> dict[str, Any]:
	candidate = _to_candidate(payload)
	model_name = os.getenv("VETORIAL_SEARCH_MODEL", DEFAULT_MODEL)
	embeddings = build_embeddings([candidate], model_name=model_name)

	with psycopg.connect(get_db_url()) as connection:
		save_embeddings_to_db(connection, [candidate], embeddings)

	return {"id": candidate.id, "status": "saved"}
