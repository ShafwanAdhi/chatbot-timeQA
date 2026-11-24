# CHRONOS offline pipeline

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
