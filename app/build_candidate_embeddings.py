from __future__ import annotations
from pipe import map

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import uuid

try:
	from sentence_transformers import SentenceTransformer
except ModuleNotFoundError as exc:
	raise SystemExit(
		"Missing dependency: install with 'pip install sentence-transformers'."
	) from exc

try:
	import psycopg
except ModuleNotFoundError as exc:
	raise SystemExit(
		"Missing dependency: install with 'pip install psycopg[binary]'."
	) from exc


@dataclass(frozen=True)
class Experience:
	job_title: str
	job_description: str


@dataclass(frozen=True)
class Candidate:
	id: str
	name: str
	profile_description: str
	experiences: list[Experience]


def load_candidates(file_path: Path) -> list[Candidate]:
	data = json.loads(file_path.read_text(encoding="utf-8"))

	return list(
		data
		| map(lambda item: Candidate(
			id=str(uuid.uuid4()),
			name=item["name"], 
			profile_description=item["profile_description"], 
			experiences=load_experiences(item["experiences"])))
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

def repeat_text(text: str, times: int) -> str:
	return (text.strip() + " ") * max(times, 0)


def build_weighted_text(candidate: Candidate) -> str:
	# Weights: title=3, tasks=1.5, profile=1
	# Approximate 1.5 by using ratio 3:2:1 for text repetition.
	parts: list[str] = []
	parts.append(repeat_text(candidate.profile_description, 1))

	for experience in candidate.experiences:
		parts.append(repeat_text(experience.job_title, 3))
		parts.append(repeat_text(experience.job_description, 2))

	return " ".join(part.strip() for part in parts if part.strip())


def build_embeddings(candidates: list[Candidate], model_name: str) -> list[list[float]]:
	model = SentenceTransformer(model_name)
	weighted_texts = [build_weighted_text(candidate) for candidate in candidates]
	embeddings = model.encode(weighted_texts, normalize_embeddings=True)
	return embeddings.tolist()


def save_embeddings(output_path: Path, candidates: list[Candidate], embeddings: list[list[float]]) -> None:
	payload = []
	for candidate, vector in zip(candidates, embeddings):
		payload.append(
			{
				"id": candidate.id,
				"name": candidate.name,
				"profile_description": candidate.profile_description,
				"experiences": [
					{
						"job_title": experience.job_title,
						"job_description": experience.job_description,
					}
					for experience in candidate.experiences
				],
				"embedding": vector,
			}
		)

	output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def ensure_table(connection: "psycopg.Connection") -> None:
	with connection.cursor() as cursor:
		cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
		cursor.execute(
			"""
			CREATE TABLE IF NOT EXISTS candidate_embeddings (
				id TEXT PRIMARY KEY,
				name TEXT NOT NULL,
				profile_description TEXT NOT NULL,
				experiences JSONB NOT NULL,
				embedding vector(384) NOT NULL
			);
			"""
		)
	connection.commit()


def vector_to_sql_literal(vector: list[float]) -> str:
	return "[" + ",".join(f"{value:.6f}" for value in vector) + "]"


def save_embeddings_to_db(
	connection: "psycopg.Connection",
	candidates: list[Candidate],
	embeddings: list[list[float]],
) -> None:
	ensure_table(connection)
	with connection.cursor() as cursor:
		for candidate, vector in zip(candidates, embeddings):
			experiences_payload = [
				{
					"job_title": experience.job_title,
					"job_description": experience.job_description,
				}
				for experience in candidate.experiences
			]
			cursor.execute(
				"""
				INSERT INTO candidate_embeddings (
					id,
					name,
					profile_description,
					experiences,
					embedding
				)
				VALUES (%s, %s, %s, %s, %s::vector)
				ON CONFLICT (id) DO UPDATE SET
					name = EXCLUDED.name,
					profile_description = EXCLUDED.profile_description,
					experiences = EXCLUDED.experiences,
					embedding = EXCLUDED.embedding;
				""",
				(
					candidate.id,
					candidate.name,
					candidate.profile_description,
					json.dumps(experiences_payload, ensure_ascii=True),
					vector_to_sql_literal(vector),
				),
			)
	connection.commit()


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Generate weighted candidate embeddings from a JSON file."
	)
	parser.add_argument(
		"--input",
		default="/home/gabriel/Área de trabalho/scripts_docker/vetorial_search/candidates.json",
		help="Path to the candidates JSON file.",
	)
	parser.add_argument(
		"--output",
		default="/home/gabriel/Área de trabalho/scripts_docker/vetorial_search/candidate_embeddings.json",
		help="Path to write the embeddings JSON file.",
	)
	parser.add_argument(
		"--model",
		default="sentence-transformers/all-MiniLM-L6-v2",
		help="Sentence Transformers model name.",
	)
	parser.add_argument(
		"--db-url",
		default="postgresql://postgres:postgres@localhost:5432/vetorial_search",
		help="PostgreSQL connection string for pgvector.",
	)
	parser.add_argument(
		"--save-json",
		action="store_true",
		help="Also write embeddings to a JSON file.",
	)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	input_path = Path(args.input)
	output_path = Path(args.output)

	candidates = load_candidates(input_path)
	embeddings = build_embeddings(candidates, args.model)

	with psycopg.connect(args.db_url) as connection:
		save_embeddings_to_db(connection, candidates, embeddings)

	if args.save_json:
		save_embeddings(output_path, candidates, embeddings)
		print(f"Saved {len(candidates)} embeddings to {output_path}")
	else:
		print(f"Saved {len(candidates)} embeddings to PostgreSQL")


if __name__ == "__main__":
	main()
