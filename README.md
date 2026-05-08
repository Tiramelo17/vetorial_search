# Vetorial Search API

API simples para estudos de busca vetorial com embeddings de candidatos (perfil + experiencias).
O fluxo principal e: gerar embeddings dos candidatos, salvar no Postgres com pgvector e consultar por similaridade.

## Proposito
- Demonstrar como transformar texto em vetores (embeddings) e buscar por similaridade.
- Servir como base de estudo para FastAPI + pgvector + Sentence Transformers.
- Mostrar um pipeline completo: ingestao, persistencia e consulta.

## Como funciona (visao rapida)
1. Ingestao: monta um texto ponderado (profile + job_title + job_description).
2. Embedding: usa um modelo Sentence Transformers para gerar vetores normalizados.
3. Persistencia: salva vetores em Postgres com pgvector.
4. Busca: transforma o texto de busca em embedding e ordena por distancia.
5. Score: retorna 1 - distancia (quanto mais perto de 1, mais parecido).

## Por que essas escolhas
- Sentence Transformers: modelo pronto para embeddings de texto; bom custo/qualidade para estudo.
- PostgreSQL + pgvector: banco relacional conhecido com busca vetorial embutida; facil de subir via Docker.
- psycopg: driver moderno e simples para Postgres.
- Pydantic: tipagem e validacao de payloads com feedback claro.

## Estrutura basica
- app/main.py: endpoints.
- app/process_new_candidate.py: cria embedding e salva candidato.
- app/process_query.py: busca por similaridade.
- build_candidate_embeddings.py: gera embeddings em lote e salva no banco.
- docker-compose.yml: Postgres com pgvector.

## Requisitos
- Python 3.10+
- Docker (para o Postgres com pgvector)
- Dependencias: fastapi, pydantic, psycopg[binary], sentence-transformers, pipe

## Subindo o banco
```bash
docker compose -f vetorial_search/docker-compose.yml up -d
```

## Gerando embeddings em lote
```bash
python vetorial_search/build_candidate_embeddings.py \
  --input vetorial_search/candidates.json \
  --db-url postgresql://postgres:postgres@localhost:5432/vetorial_search
```

## API

### POST /candidate
Cria um candidato e salva o embedding. Atualmente o id e gerado no backend (UUID), mesmo que voce envie um.

Exemplo:
```bash
curl -X POST http://localhost:8000/candidate \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Ana Silva",
    "profile_description": "Engenheira de software com foco em backend.",
    "experiences": [
      {"job_title": "Backend Engineer", "job_description": "APIs em Python e Postgres"}
    ]
  }'
```

### GET /search
Busca candidatos por similaridade.

```bash
curl "http://localhost:8000/search?query=mobile%20android%20notifications%20software"
```

Resposta inclui score, calculado como 1 - distancia cosseno (com vetores normalizados).

## Configuracao via env
- VETORIAL_SEARCH_DB_URL: string de conexao Postgres.
- VETORIAL_SEARCH_MODEL: nome do modelo Sentence Transformers.

Exemplo:
```bash
export VETORIAL_SEARCH_DB_URL="postgresql://postgres:postgres@localhost:5432/vetorial_search"
export VETORIAL_SEARCH_MODEL="sentence-transformers/all-MiniLM-L6-v2"
```

## Observacoes
- O texto de cada candidato e ponderado para dar mais peso ao cargo e descricao da experiencia.
- A busca usa distancia cosseno com vetores normalizados.
- A tabela candidate_embeddings e criada automaticamente na primeira execucao.