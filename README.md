# CHRONOS

Requires Python 3.11 with SQLite FTS5 and [uv](https://docs.astral.sh/uv/). Run from the repository root.

```powershell
uv sync --locked
uv run --locked chronos data fetch
uv run --locked chronos data inspect
uv run --locked chronos index build --splits dev --limit-per-file 5
uv run --locked chronos index build
```

The audit writes `data/processed/source_manifest.json`. The first build creates a smoke corpus. The full build indexes source contexts from all official splits for the interactive demo. The first build downloads the pinned E5 model. Downloaded inputs and generated artifacts stay outside Git.

On an environment with CUDA-enabled PyTorch, pass `--device cuda` to accelerate encoding. CPU uses float32 and CUDA uses float16 for inference. Both store normalized float32 vectors and publish separate generations.

Each build prints the generation directory. Verify that directory from a separate process.

```powershell
uv run --locked chronos index verify <generation-directory>
uv run --locked pytest -q
```

The generation contains `passages.sqlite` (exact text, provenance, BM25), `faiss.index` (cosine ranking), `row_to_passage_id.json`, and `manifest.json`. Verification uses local artifacts and does not load E5. Open generations created by this pipeline or from a trusted source.

`closed_context` builds the lexical index from one TimeQA context in memory. Paper benchmark scores use that restricted candidate pool. Evaluation using the global demo corpus is transductive because it includes unlabeled test source contexts.

## Online API

Set `CHRONOS_INDEX_DIR` to one verified generation and provide `GROQ_API_KEY` through your environment or an ignored local `.env`. The default model is `openai/gpt-oss-20b`. An override via `GROQ_MODEL` needs Groq strict structured outputs.

For the online API, configure backup keys as `GROQ_API_KEY2`, `GROQ_API_KEY3`, and so on. Names such as `GROQ_API_KEY_2` also work. On a Groq HTTP 429, CHRONOS tries the next available key in numeric order and skips limited keys until the provider's `Retry-After` delay, or 60 seconds when no usable delay is provided. If all keys are limited, the API returns HTTP 429.

```powershell
$env:CHRONOS_INDEX_DIR = 'artifacts/<generation>'
uv run --locked uvicorn chronos.api:app_from_env --factory --host 127.0.0.1
```

Open http://127.0.0.1:8000 to ask a question, see source quotes, and expand the pipeline details. One FastAPI process serves the web assets and API. The demo uses the legacy CHRONOS pipeline against the configured TimeQA corpus.

For a local `.env`, add `--env-file .env` to `uv run`. From another terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/api/v1/ask -Method Post -ContentType application/json -Body (@{
    question = 'What position did Ian Gibson hold before Mar 2000?'
    top_k = 5
} | ConvertTo-Json)
```

The ask endpoint returns `SUPPORTED`, `TENTATIVE`, `UNVERIFIED`, or `INSUFFICIENT_EVIDENCE`. The browser uses `POST /api/v1/ask/trace` with the same request fields to fetch the result and pipeline details in one call. Configuration, timeout, and quota errors have distinct HTTP status and error codes. Health reports Groq configuration without making a paid call. Set `CHRONOS_DEV=1` before startup to enable `POST /api/v1/retrieve` for standalone rank inspection.

For calendar queries, CHRONOS accepts any provable overlap, including a source interval ending somewhere in the requested year. An explicit whole-period request requires coverage of the entire period. `BEFORE` and `AFTER` exclude the specified cutoff period.

Grounding uses explicit English clause patterns for positions, employers, teams, spouses, namesakes, and locations. Unrecognized phrasing can produce abstentions. Evaluate relation coverage on TimeQA dev before freezing benchmark settings.
