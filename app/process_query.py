from __future__ import annotations

import json
import os
import re
from typing import Any, List

import psycopg
from sentence_transformers import SentenceTransformer

from .models import CandidateDTO, ExperienceDTO


WORD_PATTERN = re.compile(r"\b[a-z0-9_]+\b", re.IGNORECASE)
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_DB_URL = "postgresql://postgres:postgres@localhost:5432/vetorial_search"


_model: SentenceTransformer | None = None


def tokenize(text: str) -> List[str]:
	return WORD_PATTERN.findall(text.lower())


def normalize_query(text: str) -> str:
	tokens = tokenize(text)
	return " ".join(tokens)


def vector_to_sql_literal(vector: List[float]) -> str:
	return "[" + ",".join(f"{value:.6f}" for value in vector) + "]"


def get_model(model_name: str) -> SentenceTransformer:
	global _model
	if _model is None:
		_model = SentenceTransformer(model_name)
	return _model


def get_db_url() -> str:
	return os.getenv("VETORIAL_SEARCH_DB_URL", DEFAULT_DB_URL)


def find_candidates(query: str, limit: int = 3) -> dict[str, Any]:
	normalized_query = normalize_query(query)
	model_name = os.getenv("VETORIAL_SEARCH_MODEL", DEFAULT_MODEL)
	model = get_model(model_name)
	query_embedding = model.encode([normalized_query], normalize_embeddings=True)[0]
	query_vector = vector_to_sql_literal(query_embedding.tolist())

	results: List[CandidateDTO] = []
	with psycopg.connect(get_db_url()) as connection:
		with connection.cursor() as cursor:
			cursor.execute(
				"""
				SELECT
					id,
					name,
					profile_description,
					experiences,
					1 - (embedding <=> %s::vector) AS score
				FROM candidate_embeddings
				ORDER BY embedding <=> %s::vector
				LIMIT %s;
				""",
				(query_vector, query_vector, limit),
			)

			for row in cursor.fetchall():
				row_id, name, profile_description, experiences, score = row
				if isinstance(experiences, str):
					experiences_data = json.loads(experiences)
				else:
					experiences_data = experiences

				experiences_dto = [
					ExperienceDTO(
						job_title=item["job_title"],
						job_description=item["job_description"],
					)
					for item in experiences_data
				]
				results.append(
					CandidateDTO(
						id=row_id,
						name=name,
						profile_description=profile_description,
						experiences=experiences_dto,
						score=round(float(score), 4),
					)
				)

	return {
		"query": query,
		"query_tokens": tokenize(query),
		"results": results,
	}
