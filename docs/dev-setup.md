# Local Development Setup

This project supports two explicit generation backends:
- FastAPI in `backend/` (recommended for production and Railway parity)
- Next.js Route Handlers under `/api/generate/*`

## 1) Install tool versions

Recommended versions:
- Bun: `1.3.11`
- Python: `3.14.x` (required for FastAPI backend work)
- uv: `0.11.2` (required for FastAPI backend work)
- Docker: latest stable

Install/check:

```bash
bun --version
python3 --version
uv --version
docker --version
```

Expected:
- Bun prints `1.3.11` (or a compatible `1.3.x`)
- Python starts with `3.14`

## 2) Install root JS dependencies

```bash
bun install
```

## 3) Install backend JS dependencies

```bash
cd backend
bun install --frozen-lockfile
cd ..
```

This installs the FastAPI backend's Mermaid validator dependencies from `backend/bun.lock`.

## 4) Sync backend Python dependencies with uv

```bash
cd backend
uv sync --no-install-project
cd ..
```

This creates `backend/.venv` and installs pinned Python dependencies from `backend/uv.lock`.

Mermaid validation uses the same Mermaid + DOMPurify bootstrap strategy across both generation backends. The `next` backend runs it in-process, and the FastAPI backend invokes `backend/scripts/validate_mermaid.mjs`, so the backend runtime depends on Bun being available in addition to Python.

## 5) Configure environment variables

```bash
cp .env.example .env
```

Then set at least:
- `STORAGE_PROVIDER`
- `AI_PROVIDER`
- One provider credential or local endpoint:
  `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, or `LMSTUDIO_BASE_URL` + `LMSTUDIO_MODEL`

Optional:
- `LOCAL_STORAGE_DIR` when `STORAGE_PROVIDER=local` (defaults to `.local-data/gitdiagram`)
- `CACHE_KEY_SECRET` when you want stable private-repo cache keys across restarts
- `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_PUBLIC_BUCKET`, and `R2_PRIVATE_BUCKET` when `STORAGE_PROVIDER=remote`
- `UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN` when `STORAGE_PROVIDER=remote`
- `OPENAI_MODEL` when `AI_PROVIDER=openai` (defaults to `gpt-5.4-mini`)
- `OPENAI_COMPLIMENTARY_GATE_ENABLED` to hard-stop default-key OpenAI mini usage at the configured daily free-token ceiling
- `OPENAI_COMPLIMENTARY_DAILY_LIMIT_TOKENS` when the complimentary gate is enabled (defaults to `10000000`)
- `OPENAI_COMPLIMENTARY_MODEL_FAMILY` when the complimentary gate is enabled (defaults to `gpt-5.4-mini`)
- `OPENROUTER_MODEL` when `AI_PROVIDER=openrouter` (defaults to `openai/gpt-5.4`)
- `OPENROUTER_SITE_URL` and `OPENROUTER_APP_NAME` for OpenRouter attribution headers
- `LMSTUDIO_BASE_URL` when `AI_PROVIDER=lmstudio` (defaults to `http://127.0.0.1:1234/v1`)
- `LMSTUDIO_MODEL` when `AI_PROVIDER=lmstudio` (defaults to `local-model`, but you should set the exact model id exposed by LM Studio)
- `LMSTUDIO_API_KEY` when your local proxy expects a bearer token (optional; defaults to a placeholder)
- `GITHUB_PAT`
- `NEXT_PUBLIC_POSTHOG_KEY`
- `NEXT_PUBLIC_GENERATION_BACKEND`
- `NEXT_PUBLIC_GENERATE_API_BASE_URL` when `NEXT_PUBLIC_GENERATION_BACKEND=fastapi`

Example OpenRouter local config:

```bash
AI_PROVIDER=openrouter
OPENROUTER_API_KEY=...
OPENROUTER_MODEL=openai/gpt-5.4
OPENROUTER_SITE_URL=http://localhost:3000
OPENROUTER_APP_NAME=GitDiagram
```

Example LM Studio local config:

```bash
STORAGE_PROVIDER=local
LOCAL_STORAGE_DIR=.local-data/gitdiagram
AI_PROVIDER=lmstudio
LMSTUDIO_BASE_URL=http://127.0.0.1:1234/v1
LMSTUDIO_MODEL=google/gemma-4-e2b
LMSTUDIO_API_KEY=lm-studio
```

## 6) Start local services

Simplest local mode:

```bash
bun run dev
```

with:
- `NEXT_PUBLIC_GENERATION_BACKEND=next`

This mode now works without R2 or Upstash as long as `STORAGE_PROVIDER=local`.
The local storage fallback currently applies to the in-repo `next` generation backend.

Production-parity mode:

```bash
bun run dev
```

Start FastAPI backend (recommended for production parity):

```bash
docker-compose up --build -d
docker-compose logs -f api
```

or

```bash
bun run dev:backend
```

The checked-in `docker-compose.yml` preserves the container's `.venv` and `node_modules`, so the production-parity container does not depend on host-installed backend dependencies after `docker-compose up --build`.

If the FastAPI backend is running locally at `http://localhost:8000`, set:
- `NEXT_PUBLIC_GENERATION_BACKEND=fastapi`
- `NEXT_PUBLIC_GENERATE_API_BASE_URL=http://localhost:8000/generate`

If you want to use the Next.js Route Handlers instead, set:
- `NEXT_PUBLIC_GENERATION_BACKEND=next`

## 7) Verification commands

Run all baseline checks:

```bash
bun run check
bun run test
bun run build
```

FastAPI backend checks:

```bash
cd backend
uv run pytest -q
uv run python -m compileall app
cd ..
```

If all pass, your local environment is ready.
