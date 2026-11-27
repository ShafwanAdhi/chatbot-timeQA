"""Reproducible sampled or full TimeQA evaluation with local diagnostics."""

import argparse
import json
import os
import re
import string
from collections import Counter
from hashlib import sha256
from heapq import nsmallest
from pathlib import Path
from subprocess import check_output
from time import monotonic, sleep
from types import SimpleNamespace

from chronos.llm import DIRECT_PROMPT, SOURCE_LABEL_PROMPT, direct_answer
from chronos.timeqa import REVISION, SOURCES, iter_rows, project_context, source_digest

PUNCTUATION = str.maketrans("", "", string.punctuation)


def normalize_answer(value: str) -> str:
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", value.lower().translate(PUNCTUATION)).split())


def select_legacy_label(baseline: str | None, result: dict) -> str | None:
    if not baseline or result["status"] != "SUPPORTED" or result["conflicts"] or len(result["answers"]) != 1:
        return baseline
    label, = result["answers"]
    left, right = (f" {normalize_answer(value)} " for value in (baseline, label))
    if not left.strip() or not right.strip() or left == right or not (left in right or right in left):
        return baseline
    for evidence in result["evidence"]:
        quote = f" {normalize_answer(evidence['quote'])} "
        if evidence["answer"] == label and left in quote and right in quote:
            return label
    return baseline


def quota_wait_seconds(header: str) -> int:
    return int(header) if re.fullmatch(r"[0-9]{1,9}", header) else 35


def ranked_passage_hash(ids: list[str]) -> str:
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def page_bootstrap(pairs: list[tuple[list[str], float, float]]) -> list[float] | None:
    import numpy as np

    deltas, sizes = Counter(), Counter()
    for (_, _, idx), reference, candidate in pairs:
        page = idx.partition("#")[0]
        deltas[page] += candidate - reference
        sizes[page] += 1
    if not sizes:
        return None
    counts = np.array(list(sizes.values()))
    differences = np.array([deltas[page] for page in sizes])
    rng = np.random.default_rng(42)
    samples = []
    for _ in range(2000):
        draw = rng.integers(len(counts), size=len(counts))
        samples.append(differences[draw].sum() / counts[draw].sum())
    return np.quantile(samples, [0.025, 0.975]).tolist()


def paired_scores(reference: list[dict], candidate: list[dict], *,
                  include_ci: bool = False, compare_neighbors: bool = False) -> dict:
    left = {tuple(row["id"]): row for row in reference}
    right = {tuple(row["id"]): row for row in candidate}
    if len(left) != len(reference) or len(right) != len(candidate) or left.keys() != right.keys():
        raise ValueError("paired reports require identical, unique case IDs")
    pairs = [(row, right[key]) for key, row in left.items()]
    hash_key = "base_passage_hash" if compare_neighbors else "passage_hash"
    if any(a.get(hash_key, a["passage_hash"]) != b.get(hash_key, b["passage_hash"]) for a, b in pairs):
        raise ValueError("paired reports require identical ranked passages")
    result = {}
    for level in ("all", "easy", "hard"):
        group = [(a, b) for a, b in pairs if level == "all" or a["id"][1] == level]
        scored = [(a, b) for a, b in group
                  if all(row["error"] in (None, "GROQ_INVALID_OUTPUT") for row in (a, b))]
        result[level] = {"paired": len(scored), "excluded_provider_errors": len(group) - len(scored)}
        for i, name in enumerate(("reference", "candidate")):
            for metric in ("em", "f1"):
                result[level][f"{name}_{metric}"] = (
                    sum(pair[i][metric] for pair in scored) / len(scored) if scored else None
                )
        if include_ci:
            for metric in ("em", "f1"):
                result[level][f"delta_{metric}_ci95"] = page_bootstrap(
                    [(a["id"], a[metric], b[metric]) for a, b in scored]
                )
    return result


def score(prediction: str | None, targets: tuple[str, ...]) -> tuple[int, float]:
    pred = normalize_answer(prediction or "")
    best = 0.0
    exact = 0
    for target in targets or ("",):
        gold = normalize_answer(target)
        exact |= int(pred == gold)
        left, right = pred.split(), gold.split()
        common = sum((Counter(left) & Counter(right)).values())
        overlap = 2 * common / (len(left) + len(right)) if left or right else 1.0
        best = max(best, overlap)
    return exact, best


def evidence_comparison(reference: list[dict], candidate: list[dict]) -> dict:
    baseline = {tuple(row["id"]): row for row in reference}
    reports = {}
    for phase in ("with_baseline_fallback", "initial_evidence", "adaptive_evidence"):
        rows = []
        for row in candidate:
            base = baseline.get(tuple(row["id"]))
            if base is None or row["targets"] != base["targets"]:
                raise ValueError("evidence reports require identical case IDs and targets")
            if phase == "adaptive_evidence":
                rows.append(row)
                continue
            prediction = row.get("initial_answer")
            error = row["error"] if "initial_answer" not in row else None
            if phase == "with_baseline_fallback" and not prediction:
                prediction = next(iter(base["answers"]), None)
                error = base["error"]
            em, f1 = score(prediction, row["targets"]) if not error else (0, 0.0)
            rows.append(row | dict(em=em, f1=f1, error=error, answers=[prediction] if prediction else []))
        report = paired_scores(reference, rows, include_ci=True, compare_neighbors=True)
        for level, metrics in report.items():
            group = [(baseline[tuple(row["id"])], row) for row in rows if level == "all" or row["id"][1] == level]
            metrics.update(
                corrections=sum(left["em"] < right["em"] for left, right in group),
                regressions=sum(left["em"] > right["em"] for left, right in group),
                answerable_abstentions=sum(not r["answers"] and bool(r["targets"]) and not r["error"] for _, r in group),
                unanswerable_abstentions=sum(not r["answers"] and not r["targets"] and not r["error"] for _, r in group),
                provider_errors=sum(r["error"] is not None for _, r in group),
            )
        reports[phase] = report
    return reports


def select_rows(raw_dir, source, limit, seed, *, cases=None, excluded_pages=()):
    rows = (
        row for row in iter_rows(raw_dir, source)
        if (cases is None or row.key in cases) and row.idx.split("#", 1)[0] not in excluded_pages
    )
    if limit is None:
        return rows
    # Rank identities only. Labels and passage content cannot affect membership.
    return nsmallest(
        limit, rows, key=lambda row: sha256(f"{seed}:{row.split}:{row.level}:{row.idx}".encode()).digest()
    )


def run(args):
    import httpx

    from chronos.anchored import ANCHORED_PROMPT, HISTORY_PROMPT
    from chronos.challenge import CHALLENGE_PROMPT, challenge_answer
    from chronos.embeddings import E5Encoder, MODEL, MODEL_REVISION
    from chronos.evidence_rag import EVIDENCE_PROMPT, evidence_answer
    from chronos.extraction import (
        ANCHOR_REVIEW_INSTRUCTION, EXTRACTION_PROMPT, RECOVERY_INSTRUCTION, RELATIVE_REVIEW_INSTRUCTION, REVIEW_PROMPT,
    )
    from chronos.llm import DEFAULT_MODEL, QUERY_PROMPT, DirectAnswer, Groq, ProviderError
    from chronos.pipeline import ask
    from chronos.retrieval import HybridRetriever

    if args.limit_per_level is not None and args.limit_per_level < 1:
        raise ValueError("limit per level must be positive")
    if not 1 <= args.top_k <= 30:
        raise ValueError("top-k must be between 1 and 30")
    if args.request_interval < 0:
        raise ValueError("request interval must be nonnegative")
    legacy_label = args.method == "legacy-label"
    evidence_rag = args.method == "evidence-rag"
    e3 = args.method in ("e3", "legacy-label")
    if legacy_label and (args.fact_strategy != "legacy" or args.relation_history):
        raise ValueError("legacy-label requires legacy extraction without relation history")
    if args.extractor_model and (args.method == "e1" or evidence_rag or (e3 and args.fact_strategy == "anchored")):
        raise ValueError("extractor model requires FactBatch extraction")
    if evidence_rag and (args.top_k != 5 or args.expand_neighbors or args.relation_history or
                         args.allow_partial_time or args.allow_unverified_answer or args.fact_strategy != "legacy"):
        raise ValueError("evidence-rag starts from Top-5 and manages its own evidence and expansion")
    partial = legacy_label or args.allow_partial_time
    unverified = legacy_label or args.allow_unverified_answer
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY is required")
    sources = [source for source in SOURCES if source.split == args.split]
    hashes = {s.filename: source_digest(args.raw_dir / s.filename, s) for s in sources}
    model = os.getenv("GROQ_MODEL", DEFAULT_MODEL)
    case_file = args.cases or args.exclude_pages_from
    cases, excluded_pages = None, set()
    if case_file:
        with case_file.open(encoding="utf-8") as report:
            keys = {tuple(row["id"]) for line in report if (row := json.loads(line))["kind"] == "result"}
        if not keys or any(len(key) != 3 or key[0] != args.split for key in keys):
            raise ValueError("case report must contain results from the selected split")
        if args.cases:
            if args.limit_per_level is not None:
                raise ValueError("use either --cases or --limit-per-level")
            cases = keys
        else:
            excluded_pages = {key[2].split("#", 1)[0] for key in keys}
    pinned = {}
    if args.pin_passages:
        with args.pin_passages.open(encoding="utf-8") as report:
            for line in report:
                row = json.loads(line)
                if row["kind"] == "result":
                    pinned[tuple(row["id"])] = row.get("base_passage_hash") or ranked_passage_hash(row["ranked_passages"])
    prompt = DIRECT_PROMPT if args.method == "e1" else (
        QUERY_PROMPT + EXTRACTION_PROMPT + REVIEW_PROMPT + DIRECT_PROMPT + RECOVERY_INSTRUCTION
    )
    if e3 and args.fact_strategy == "anchored":
        prompt = QUERY_PROMPT + ANCHORED_PROMPT + REVIEW_PROMPT + ANCHOR_REVIEW_INSTRUCTION
    elif e3 and args.fact_strategy == "scoped-time":
        prompt += ANCHOR_REVIEW_INSTRUCTION + RELATIVE_REVIEW_INSTRUCTION
    if e3 and unverified:
        prompt += SOURCE_LABEL_PROMPT
    if e3 and args.relation_history:
        prompt += HISTORY_PROMPT + ANCHOR_REVIEW_INSTRUCTION
    if args.method == "challenge":
        prompt = DIRECT_PROMPT + QUERY_PROMPT + EXTRACTION_PROMPT + REVIEW_PROMPT + CHALLENGE_PROMPT
    if args.method == "challenge" or (e3 and args.fact_strategy == "legacy"):
        prompt += ANCHOR_REVIEW_INSTRUCTION
    if evidence_rag:
        prompt = EVIDENCE_PROMPT + QUERY_PROMPT
    metadata = {
        "kind": "manifest", "revision": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dataset_revision": REVISION, "sources": hashes, "split": args.split, "seed": args.seed,
        "limit_per_level": args.limit_per_level, "mode": "closed_context", "top_k": args.top_k,
        "model": model, "embedding": MODEL, "embedding_revision": MODEL_REVISION,
        "prompt_hash": sha256(prompt.encode()).hexdigest(), "method": args.method,
        "request_interval": args.request_interval,
        "case_report_hash": sha256(case_file.read_bytes()).hexdigest() if case_file else None,
        "case_filter": "include" if args.cases else "exclude_pages" if case_file else None,
        "pinned_passages": sha256(args.pin_passages.read_bytes()).hexdigest() if args.pin_passages else None,
        "expand_neighbors": args.expand_neighbors,
        "fact_strategy": args.fact_strategy if e3 else None,
    }
    if partial:
        metadata["allow_partial_time"] = True
    if unverified:
        metadata["allow_unverified_answer"] = True
    if args.relation_history:
        metadata["relation_history"] = True
    if args.method == "challenge" or (e3 and args.extractor_model):
        metadata["extractor_model"] = args.extractor_model or model
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metrics = {"all": Counter(), "easy": Counter(), "hard": Counter()}
    completed = set()

    def count(level, em, f1, error, answers, targets, any_em):
        for bucket in (metrics["all"], metrics[level]):
            bucket.update(dict(
                rows=1, scored=int(error is None), em=em, f1=f1, any_em=any_em,
                provider_errors=int(error is not None), abstentions=int(not answers and not error),
                answerable_abstentions=int(bool(targets) and not answers and not error),
                unanswerable_predictions=int(not targets and bool(answers) and not error),
            ))

    if args.resume:
        with args.output.open(encoding="utf-8") as partial:
            if json.loads(next(partial, "{}")) != metadata:
                raise ValueError("resume requires the original benchmark manifest")
            for line in partial:
                row = json.loads(line)
                if row["kind"] != "result" or tuple(row["id"]) in completed:
                    raise ValueError("resume requires a partial report with unique results")
                completed.add(tuple(row["id"]))
                count(row["id"][1], row["em"], row["f1"], row["error"], row["answers"],
                      row["targets"], row["any_em"])

    mode = "a" if args.resume else "x"
    usage = Counter()
    request_after = 0.0

    def pace_request(_request):
        nonlocal request_after
        sleep(max(0, request_after - monotonic()))
        request_after = monotonic() + args.request_interval

    def count_provider(response):
        nonlocal request_after
        usage["calls"] += 1
        if not response.is_success:
            usage["http_errors"] += 1
            return
        try:
            response.read()
            tokens = response.json().get("usage", {}).get("total_tokens", 0)
            if isinstance(tokens, int):
                usage["tokens"] += tokens
        except ValueError:
            pass

    with args.output.open(mode, encoding="utf-8") as output, httpx.Client(
        timeout=35, event_hooks={"request": [pace_request], "response": [count_provider]},
    ) as client:
        def write(row):
            print(json.dumps(row), file=output, flush=True)

        if not args.resume:
            write(metadata)
        groq = Groq(api_key, client, model)
        extractor = Groq(api_key, client, args.extractor_model) if args.extractor_model else groq
        retriever = HybridRetriever(E5Encoder())
        for source in sources:
            for row in select_rows(args.raw_dir, source, args.limit_per_level, args.seed,
                                   cases=cases, excluded_pages=excluded_pages):
                if row.key in completed:
                    continue
                usage.clear()
                started = monotonic()
                answers, error = [], None
                context = project_context(row)
                hits = retriever.retrieve(row.question, args.top_k, source=context)
                base_ids = [hit.passage.passage_id for hit in hits]
                if args.pin_passages and ranked_passage_hash(base_ids) != pinned.get(row.key):
                    raise ValueError(f"ranked passages differ from pinned report for {row.key}")
                if args.expand_neighbors:
                    hits = retriever.expand_context(hits, context)
                passages = [hit.passage for hit in hits]
                passage_ids = [passage.passage_id for passage in passages]
                trace = {}
                try:
                    if args.method == "e1":
                        direct = direct_answer(groq, row.question, passages)
                        answers = [direct] if direct and direct.strip() else []
                    elif args.method == "challenge":
                        challenged = challenge_answer(groq, extractor, row.question, passages, trace)
                        answers = [challenged] if challenged else []
                    elif evidence_rag:
                        selected, used = evidence_answer(groq, retriever, row.question, hits, context, trace)
                        passages = [hit.passage for hit in used]
                        passage_ids = [passage.passage_id for passage in passages]
                        answers = [selected] if selected else []
                        error = trace.get("retry_evidence", {}).get("error")
                    else:
                        fixed = SimpleNamespace(retrieve=lambda *_args, **_kwargs: hits,
                                                expand_history=retriever.expand_history)
                        baseline = None
                        if legacy_label:
                            direct = direct_answer(groq, row.question, passages)
                            baseline = DirectAnswer(answer=direct if direct and direct.strip() else None)
                        try:
                            result = ask(
                                fixed, groq, row.question, args.top_k, source=context,
                                trace=trace, fact_strategy=args.fact_strategy, allow_partial_time=partial,
                                allow_unverified_answer=unverified, relation_history=args.relation_history,
                                extractor=extractor, baseline=baseline,
                            )
                        except ProviderError as exc:
                            if not legacy_label or exc.code != "GROQ_INVALID_OUTPUT":
                                raise
                            trace["legacy_error"] = exc.code
                            trace["legacy_failed_stage"] = exc.stage
                            result = None
                        if legacy_label:
                            legacy = result.model_dump() if result is not None else None
                            selected = select_legacy_label(baseline.answer, legacy) if legacy else baseline.answer
                            trace.update(baseline_answer=baseline.answer, legacy=legacy,
                                         baseline_overridden=selected != baseline.answer)
                            answers = [selected] if selected else []
                        else:
                            answers = result.answers
                except ProviderError as exc:
                    if exc.code != "GROQ_INVALID_OUTPUT":
                        raise ValueError(f"{exc.code} on {row.key}. Resume this report with --resume.") from exc
                    error = exc.code
                prediction = answers[0] if answers else None
                em, f1 = score(prediction, row.targets) if not error else (0, 0.0)
                any_em = max((score(answer, row.targets)[0] for answer in answers), default=em)
                trace.pop("passages", None)
                answer_in_passages = any(
                    (gold := normalize_answer(target)) and
                    any(f" {gold} " in f" {normalize_answer(passage.text)} " for passage in passages)
                    for target in row.targets
                )
                write({
                    "kind": "result", "id": row.key, "question": row.question, "targets": row.targets,
                    "answers": answers, "em": em, "f1": f1, "error": error,
                    "any_em": any_em, "ranked_passages": passage_ids,
                    "passage_hash": ranked_passage_hash(passage_ids),
                    "base_passage_hash": ranked_passage_hash(base_ids),
                    "answer_in_passages": answer_in_passages, "provider": dict(usage),
                    "elapsed_seconds": round(monotonic() - started, 3), **trace,
                })
                count(row.level, em, f1, error, answers, row.targets, any_em)
                completed.add(row.key)
                print(row.level, metrics[row.level]["rows"], f"EM={em}", error or "", flush=True)
        if cases is not None and completed != cases:
            raise ValueError("some case IDs were not found in the pinned split")
        summary = {
            group: {**counts, **{
                metric: counts[metric] / counts["rows"] if counts["rows"] else None
                for metric in ("em", "f1", "any_em")
            }}
            for group, counts in metrics.items()
        }
        write({"kind": "summary", **summary})
        print(json.dumps(summary, indent=2), flush=True)
    if args.compare_to:
        def results(path):
            with path.open(encoding="utf-8") as report:
                manifest = json.loads(next(report, "{}"))
                rows = [json.loads(line) for line in report]
            if not rows or rows[-1]["kind"] != "summary":
                raise ValueError("pairing requires completed reports")
            return manifest, rows[:-1]

        reference_manifest, reference = results(args.compare_to)
        _, candidate = results(args.output)
        for field in ("dataset_revision", "sources", "split", "mode", "model", "embedding_revision", "top_k"):
            if reference_manifest.get(field) != metadata[field]:
                raise ValueError(f"paired reports disagree on {field}")
        if evidence_rag:
            if reference_manifest.get("method") != "e1" or reference_manifest.get("expand_neighbors"):
                raise ValueError("evidence-rag requires a Top-5 E1 reference")
            print(json.dumps({"kind": "paired", **evidence_comparison(reference, candidate)}, indent=2), flush=True)
            return
        compare_neighbors = reference_manifest.get("expand_neighbors", False) != args.expand_neighbors
        if compare_neighbors:
            ref_extractor = reference_manifest.get("extractor_model", model)
            if ref_extractor != (args.extractor_model or model) or any(
                reference_manifest.get(field) != metadata[field] for field in ("method", "prompt_hash", "revision")
            ):
                raise ValueError("neighbor ablation requires the same method, prompts, extractor, and revision")
        print(json.dumps({"kind": "paired", **paired_scores(
            reference, candidate, include_ci=True, compare_neighbors=compare_neighbors,
        )}, indent=2), flush=True)


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--method", choices=("e1", "e3", "challenge", "legacy-label", "evidence-rag"), default="e3")
    parser.add_argument("--extractor-model", help="Model for FactBatch extraction")
    parser.add_argument("--fact-strategy", choices=("legacy", "anchored", "scoped-time"), default="legacy")
    parser.add_argument("--allow-partial-time", action="store_true", help="Score qualified temporal answers")
    parser.add_argument("--allow-unverified-answer", action="store_true", help="Score cited RAG proposals on abstention")
    parser.add_argument("--relation-history", action="store_true", help="Try relation history with targeted evidence expansion")
    parser.add_argument("--limit-per-level", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--request-interval", type=int, default=12, help="Minimum seconds between Groq requests")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pin-passages", type=Path, help="Fail if initial ranking differs from this report")
    parser.add_argument("--expand-neighbors", action="store_true", help="Append up to three adjacent chunks")
    parser.add_argument("--compare-to", type=Path, help="Compare with a completed compatible report")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--cases", type=Path, help="Replay case IDs from an existing JSONL report")
    selection.add_argument("--exclude-pages-from", type=Path, help="Exclude pages from an existing JSONL report")
    parser.set_defaults(run=run)
