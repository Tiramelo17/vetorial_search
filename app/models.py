from __future__ import annotations

from typing import List

from pydantic import BaseModel


class ExperienceDTO(BaseModel):
	job_title: str
	job_description: str


class CandidateDTO(BaseModel):
	id: str
	name: str
	profile_description: str
	experiences: List[ExperienceDTO]
	score: float


class CandidateCreateDTO(BaseModel):
	id: str | None = None
	name: str
	profile_description: str
	experiences: List[ExperienceDTO]


class SearchResponse(BaseModel):
	query: str
	query_tokens: List[str]
	results: List[CandidateDTO]
