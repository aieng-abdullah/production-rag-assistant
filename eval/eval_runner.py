"""RAGAS quality eval (local-only gate — not in CI).

Runs Faithfulness / AnswerRelevancy / ContextPrecision / ContextRecall over
`data/eval_dataset.json`, compares per-metric means against thresholds,
writes `results.json`, and exits 1 when any gate fails.

    python3 eval/eval_runner.py [--workspace academic|legal]

Requires GROQ + VOYAGE + QDRANT keys in `.env` and an ingested corpus.
Samples marked `"class": "abstain"` are judged only on the metrics that do
not read `ground_truth` (faithfulness, answer_relevancy).
"""

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

# Voyage trial paces at 3 RPM — serialise ragas metric workers. Must be set
# before ragas is imported below.
os.environ["RAGAS_MAX_WORKERS"] = "1"

# Run as a script (`python3 eval/eval_runner.py`), the repo root is not on
# sys.path — and a stale PYTHONPATH could shadow `src` with another project.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from argparse import ArgumentParser

import pandas as pd
from loguru import logger

from src.config import Config
from src.db.qdrant_client import load_all_chunks
from src.generation.chain import generate
from src.generation.latency import LatencyCallbackHandler, enable as enable_latency, snapshot as latency_snapshot
from src.generation.providers import Provider, create_langchain_client
from src.generation.schema import AnswerVerificationError
from src.ingestion.embedder import _get_model as get_embedding_model
from src.retrieval.bm25_index import build_bm25_index

EVAL_DATASET_PATH = "data/eval_dataset.json"
RESULTS_PATH = "results.json"
WORKSPACES = ("academic", "legal")

THRESHOLDS = {
    "faithfulness": 0.75,
    "answer_relevancy": 0.75,
    "context_precision": 0.70,
    "context_recall": 0.70,
}

METRIC_NAMES = tuple(THRESHOLDS)

# Ground-truth metrics are meaningless for out-of-corpus/abstain samples.
ABSTAIN_METRICS = ("faithfulness", "answer_relevancy")

# The generation chain's internal repair loop fails on unlucky draws
# (quote mismatches); a fresh sample usually verifies.
GENERATE_ATTEMPTS = 3

# Columns ragas consumes — extra bookkeeping keys are stripped before the
# dataset is handed to `evaluate()`.
RAGAS_INPUT_COLUMNS = ("question", "answer", "contexts", "ground_truth")

# Per-sample-metric deadline for ragas. Its 180s default assumes an
# unpaced provider; at `VOYAGE_EMBED_PACE_S` behind a 3 RPM account, one
# sample-metric can legitimately take minutes. See `_build_run_config`.
RAGAS_TIMEOUT_S = int(os.getenv("RAGAS_TIMEOUT_S", "900"))

_llm = None
_embeddings = None


def _import_ragas():
    """Import ragas on first use, not at module import.

    `ragas.llms.base` imports `langchain_community.chat_models.vertexai`,
    which needs the optional `google-cloud-aiplatform` extra. Without it,
    importing ragas raises `ModuleNotFoundError` — and because the test
    suite imports this module for its pure score-extraction helpers, an
    eager import fails collection for every test in CI.

    Deferring the import keeps the helpers importable without the extra
    and still surfaces the real error if an actual eval run needs it.
    """
    from datasets import Dataset
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics._answer_relevance import AnswerRelevancy
    from ragas.metrics._context_precision import ContextPrecision
    from ragas.metrics._context_recall import ContextRecall
    from ragas.metrics._faithfulness import Faithfulness

    return {
        "Dataset": Dataset,
        "evaluate": evaluate,
        "LangchainLLMWrapper": LangchainLLMWrapper,
        "LangchainEmbeddingsWrapper": LangchainEmbeddingsWrapper,
        "AnswerRelevancy": AnswerRelevancy,
        "ContextPrecision": ContextPrecision,
        "ContextRecall": ContextRecall,
        "Faithfulness": Faithfulness,
    }


def _judge_provider() -> Provider:
    """Ragas judge provider: Gemini when keyed (higher free-tier limits),
    else Groq. context_precision issues one LLM call per candidate context,
    which exceeds Groq's 200K tokens/day on free tier."""
    if Config.GEMINI_API_KEY:
        return Provider("gemini", Config.GEMINI_API_KEY, Config.GEMINI_MODEL)
    return Provider("groq", Config.GROQ_API_KEY, Config.GROQ_MODEL)


def _get_llm():
    global _llm
    if _llm is None:
        client = create_langchain_client(_judge_provider())
        # Ragas sets .temperature/.n on the client before every call, but
        # with_config() below returns a pydantic RunnableBinding
        # (extra="ignore") that rejects attribute writes with ValueError.
        # So: pin the temperature Ragas would have set (0.01) on the raw
        # client, then bypass its juggling via the wrapper's flags.
        if hasattr(client, "temperature"):
            client.temperature = 0.01
        client = client.with_config(callbacks=[LatencyCallbackHandler()])
        _llm = _import_ragas()["LangchainLLMWrapper"](
            client, bypass_temperature=True, bypass_n=True
        )
    return _llm


def _get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = _import_ragas()["LangchainEmbeddingsWrapper"](
            get_embedding_model()
        )
    return _embeddings


def _build_metrics(names: Sequence[str]) -> List[Any]:
    ragas = _import_ragas()
    factories = {
        "faithfulness": lambda: ragas["Faithfulness"](llm=_get_llm()),
        "answer_relevancy": lambda: ragas["AnswerRelevancy"](
            llm=_get_llm(), embeddings=_get_embeddings()
        ),
        "context_precision": lambda: ragas["ContextPrecision"](llm=_get_llm()),
        "context_recall": lambda: ragas["ContextRecall"](llm=_get_llm()),
    }
    metrics = []
    for name in names:
        if name not in factories:
            raise KeyError(
                f"unknown metric {name!r}; known metrics: {sorted(factories)}"
            )
        metrics.append(factories[name]())
    return metrics


_bm25_indices: Dict[str, Any] = {}


def _get_pipeline(workspace: str):
    # Same workspace scope as generate()'s default vector filter —
    # a tenant-wide index would fuse cross-workspace chunks (PR-4).
    index = _bm25_indices.get(workspace)
    if index is None:
        chunks = load_all_chunks(workspace=workspace)
        index = build_bm25_index(chunks)
        _bm25_indices[workspace] = index
        logger.info(f"BM25 index built workspace={workspace} chunks={len(chunks)}")
    return index


def load_eval_dataset(file_path: str) -> List[Dict[str, Any]]:
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for item in data:
        if "question" not in item:
            raise ValueError(f"eval sample missing 'question': {item!r}")
    logger.info(f"Loaded {len(data)} evaluation samples")
    return data


def resolve_workspace(item: Dict[str, Any], default_workspace: str) -> str:
    """Per-sample `workspace` field overrides the CLI default."""
    workspace = item.get("workspace", default_workspace)
    if workspace not in WORKSPACES:
        raise ValueError(
            f"eval sample {item.get('question')!r}: "
            f"unknown workspace {workspace!r} (expected one of {WORKSPACES})"
        )
    return workspace


def run_rag(question: str, workspace: str) -> Dict[str, Any]:
    bm25_index = _get_pipeline(workspace)
    cited_answer = None
    for attempt in range(1, GENERATE_ATTEMPTS + 1):
        try:
            cited_answer = generate(
                query=question,
                bm25_index=bm25_index,
                workspace=workspace,
            )
            break
        except AnswerVerificationError as exc:
            logger.warning(
                f"generate() failed verification for {question[:60]!r} "
                f"(attempt {attempt}/{GENERATE_ATTEMPTS}): {exc}"
            )
            if attempt == GENERATE_ATTEMPTS:
                raise
    return {
        "answer": cited_answer.answer,
        "contexts": [source.text for source in cited_answer.sources],
    }


def build_eval_samples(
    eval_dataset: List[Dict[str, Any]], workspace: str
) -> List[Dict[str, Any]]:
    samples = []
    for item in eval_dataset:
        sample_workspace = resolve_workspace(item, workspace)
        sample = {
            "question": item["question"],
            "answer": None,
            "contexts": [],
            "ground_truth": item.get("ground_truth", ""),
            "workspace": sample_workspace,
            "class": item.get("class", "cite"),
            "generation_error": None,
        }
        try:
            rag_output = run_rag(item["question"], workspace=sample_workspace)
        except AnswerVerificationError as exc:
            # Corpus quirks (e.g. PDF hyphenation) can make quote verification
            # fail deterministically — record the miss instead of aborting the
            # whole run; the sample is excluded from metric means.
            logger.error(
                f"Generation failed after {GENERATE_ATTEMPTS} attempts "
                f"for {item['question'][:60]!r}: {exc}"
            )
            sample["generation_error"] = str(exc)
        else:
            sample["answer"] = rag_output["answer"]
            sample["contexts"] = rag_output["contexts"]
            logger.info(f"Sample created: {item['question'][:50]}")
        samples.append(sample)
    return samples


def resolve_metric_column(columns: Iterable[Any], metric: str) -> str:
    """Map a metric name onto the actual result column: exact match first,
    then a normalised (case/separator-insensitive) match.

    Raises KeyError when no column matches — a missing metric must fail
    loudly, never silently score 0.
    """
    available = [str(column) for column in columns]
    if metric in available:
        return metric

    def normalise(name: str) -> str:
        return re.sub(r"[^a-z0-9]", "", name.lower())

    matches = [column for column in available if normalise(column) == normalise(metric)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise KeyError(f"metric {metric!r} matches multiple columns: {matches}")
    raise KeyError(
        f"metric column {metric!r} not found in eval result; "
        f"available columns: {available}"
    )


def extract_metric_scores(df: pd.DataFrame, metrics: Sequence[str]) -> Dict[str, float]:
    """Explicit per-metric column means (never a blanket numeric mean)."""
    scores: Dict[str, float] = {}
    for metric in metrics:
        column = resolve_metric_column(df.columns, metric)
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        if values.empty:
            raise ValueError(f"metric column {column!r} contains no numeric scores")
        scores[metric] = float(values.mean())
    return scores


def mean_metric_scores(
    frames: Sequence[pd.DataFrame], metrics: Sequence[str]
) -> Dict[str, float]:
    """Count-weighted mean per metric across one or more result frames.

    A metric absent from every frame raises KeyError — ground-truth metrics
    must never fall back to 0 when their column is missing.
    """
    scores: Dict[str, float] = {}
    missing: List[str] = []
    for metric in metrics:
        total = 0.0
        count = 0
        seen = False
        for df in frames:
            try:
                column = resolve_metric_column(df.columns, metric)
            except KeyError:
                continue
            seen = True
            values = pd.to_numeric(df[column], errors="coerce").dropna()
            total += float(values.sum())
            count += int(values.size)
        if not seen or count == 0:
            missing.append(metric)
            continue
        scores[metric] = total / count
    if missing:
        # Previously this raised, discarding every metric that *did* score.
        # A run where one metric times out should still report the other
        # three — `check_thresholds` then reports the missing one as a
        # FAIL against its gate, which is what actually happened and what
        # a reader needs to see.
        logger.error(
            f"no scores computed for metrics: {missing} — "
            "reported as FAIL; likely ragas timeouts or a provider outage"
        )
    return scores


def attach_metric_scores(
    samples: List[Dict[str, Any]], df: pd.DataFrame, metrics: Sequence[str]
) -> None:
    """Write each result row's scores onto the positionally-matching sample.

    Metrics the frame does not carry (e.g. ground-truth metrics for abstain
    samples) are recorded as null.
    """
    if len(df) != len(samples):
        raise ValueError(
            f"eval result has {len(df)} rows but {len(samples)} samples were run"
        )
    for sample, (_, row) in zip(samples, df.iterrows()):
        scores: Dict[str, float | None] = {}
        for metric in metrics:
            try:
                column = resolve_metric_column(df.columns, metric)
            except KeyError:
                scores[metric] = None
                continue
            value = row[column]
            scores[metric] = None if pd.isna(value) else round(float(value), 4)
        sample["scores"] = scores


def _build_run_config(ragas: dict):
    """Deadline for a single metric evaluation, and worker count.

    Ragas' default `RunConfig.timeout` is 180s per sample-metric. On a
    3 RPM Voyage account each embeddings call can wait ~21s behind the
    pacing gate, and `context_precision` issues a fresh LLM call per
    candidate context — so a sample with several retrieved chunks blows
    past 180s. Ragas logs `Exception raised in Job[N]: TimeoutError()`,
    swallows it, and returns `np.nan`. Every sample then scores nothing
    and `mean_metric_scores` raises
    `KeyError: no scores computed for metrics: ['context_precision']`,
    which is how this gate became unrunnable rather than merely slow.

    `max_workers=1` matches the single-threaded pacing model; the
    default of 16 fans out concurrent embedding calls that a 3 RPM
    account cannot serve anyway.
    """
    from ragas.run_config import RunConfig

    return RunConfig(
        timeout=RAGAS_TIMEOUT_S,
        max_retries=3,
        max_wait=30,
        max_workers=1,
    )


def evaluate_samples(samples: List[Dict[str, Any]], metrics: Sequence[str]) -> pd.DataFrame:
    """Live ragas call — the only place API traffic happens."""
    rows = [{column: sample.get(column) for column in RAGAS_INPUT_COLUMNS} for sample in samples]
    ragas = _import_ragas()
    dataset = ragas["Dataset"].from_list(rows)
    result = ragas["evaluate"](
        dataset=dataset,
        metrics=_build_metrics(metrics),
        run_config=_build_run_config(ragas),
    )
    return result.to_pandas()


def evaluate_dataset(samples: List[Dict[str, Any]]) -> Dict[str, float]:
    """Score cite samples on all metrics, abstain samples on non-ground-truth
    metrics only, then combine into threshold-level means.

    Samples whose generation failed (no answer to judge) are excluded.
    """
    usable = [sample for sample in samples if not sample.get("generation_error")]
    scored = [sample for sample in usable if sample.get("class") != "abstain"]
    abstain = [sample for sample in usable if sample.get("class") == "abstain"]
    frames: List[pd.DataFrame] = []
    if scored:
        df = evaluate_samples(scored, METRIC_NAMES)
        attach_metric_scores(scored, df, METRIC_NAMES)
        frames.append(df)
        logger.info(f"Scored {len(scored)} cite samples on {len(METRIC_NAMES)} metrics")
    if abstain:
        df = evaluate_samples(abstain, ABSTAIN_METRICS)
        attach_metric_scores(abstain, df, METRIC_NAMES)
        frames.append(df)
        logger.info(
            f"Scored {len(abstain)} abstain samples on {len(ABSTAIN_METRICS)} metrics "
            f"(ground-truth metrics skipped)"
        )
    if not frames:
        raise ValueError("evaluation dataset produced no samples to score")
    return mean_metric_scores(frames, METRIC_NAMES)


def check_thresholds(scores: Dict[str, float]) -> Dict[str, Dict[str, Any]]:
    results = {}
    for metric, threshold in THRESHOLDS.items():
        if metric not in scores:
            # A metric with no score is a FAIL, not an exception. The gate
            # must still exit non-zero — silently passing a metric that
            # never ran would be worse than a stack trace.
            logger.error(f"no score computed for {metric!r} — counting as FAIL")
            results[metric] = {
                "score": None,
                "threshold": threshold,
                "status": "FAIL",
            }
            continue
        score = scores[metric]
        results[metric] = {
            "score": round(score, 4),
            "threshold": threshold,
            "status": "PASS" if score >= threshold else "FAIL",
        }
    return results


def gates_failed(threshold_results: Dict[str, Dict[str, Any]]) -> List[str]:
    return [
        metric
        for metric, result in threshold_results.items()
        if result["status"] == "FAIL"
    ]


def per_sample_report(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compact per-sample rows for results.json (context texts dropped)."""
    return [
        {
            "question": sample["question"],
            "answer": sample["answer"],
            "contexts_count": len(sample["contexts"]),
            "ground_truth": sample["ground_truth"],
            "workspace": sample["workspace"],
            "class": sample["class"],
            "generation_error": sample.get("generation_error"),
            "scores": sample.get("scores", {}),
        }
        for sample in samples
    ]


def save_results(
    scores: Dict[str, float],
    threshold_results: Dict[str, Dict[str, Any]],
    per_sample: List[Dict[str, Any]],
    workspace: str,
    output_path: str,
    generation_failure_count: int,
    latency: Dict[str, Any] | None = None,
) -> None:
    report = {
        "workspace": workspace,
        "metric_scores": scores,
        "threshold_results": threshold_results,
        "generation_failure_count": generation_failure_count,
        "per_sample": per_sample,
    }
    if latency is not None:
        report["latency"] = latency
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Results saved to {output_path}")


def _scored_count(row: Dict[str, Any]) -> int:
    return sum(value is not None for value in (row.get("scores") or {}).values())


def merge_results(paths: Sequence[str]) -> Dict[str, Any]:
    """Combine partial run files (free-tier day splits) into one report.

    Rows are deduplicated by question, keeping whichever copy carries more
    non-null metric scores, so a re-run of one slice upgrades the row
    instead of duplicating it. Means are count-weighted via
    `mean_metric_scores` — the same function a single run uses, so merged
    numbers are arithmetically identical to one full run.

    Latency percentiles are deliberately dropped: p50/p95 from separate
    runs cannot be merged honestly, and a weighted average of
    percentiles would be a lie. `save_results` omits the key.
    """
    merged: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    workspace = "academic"
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            report = json.load(handle)
        workspace = report.get("workspace", workspace)
        for row in report.get("per_sample", []):
            key = row["question"]
            if key not in merged:
                merged[key] = row
                order.append(key)
            elif _scored_count(row) > _scored_count(merged[key]):
                merged[key] = row
    rows = [merged[key] for key in order]
    if not rows:
        raise ValueError(f"no per_sample rows found in: {', '.join(paths)}")
    # Rows with no scores (generation failures, not-yet-run slices) become
    # all-NaN and drop out of every per-metric mean via dropna.
    frame = pd.DataFrame([(row.get("scores") or {}) for row in rows])
    scores = mean_metric_scores([frame], METRIC_NAMES)
    scored = sum(1 for row in rows if _scored_count(row))
    logger.info(
        f"merged {len(paths)} file(s): {len(rows)} samples, {scored} with scores"
    )
    if scored < len(rows):
        logger.warning(
            f"{len(rows) - scored} sample(s) still unscored — "
            "run the missing --offset/--limit slices and merge again"
        )
    return {
        "workspace": workspace,
        "metric_scores": scores,
        "threshold_results": check_thresholds(scores),
        "generation_failure_count": sum(
            1 for row in rows if row.get("generation_error")
        ),
        "per_sample": rows,
    }


def run_merge(paths: Sequence[str], output_path: str = RESULTS_PATH) -> int:
    """Offline merge: no API keys, no config validation, no live calls."""
    report = merge_results(paths)
    save_results(
        report["metric_scores"],
        report["threshold_results"],
        report["per_sample"],
        report["workspace"],
        output_path,
        generation_failure_count=report["generation_failure_count"],
        latency=None,
    )
    print("\n==============================")
    print("Merged RAG Evaluation Results")
    print("==============================")
    for metric, result in report["threshold_results"].items():
        score = "n/a" if result["score"] is None else f"{result['score']:.4f}"
        print(f"{metric}: {score} (threshold={result['threshold']}) => {result['status']}")
    failed = gates_failed(report["threshold_results"])
    if failed:
        print(f"FAILED gates: {', '.join(failed)}")
        return 1
    print("ALL GATES PASS")
    return 0


def parse_args(argv: Sequence[str] | None = None):
    parser = ArgumentParser(description="Run the RAGAS quality eval (local-only gate).")
    parser.add_argument(
        "--workspace",
        choices=WORKSPACES,
        default="academic",
        help="Default workspace for samples without an explicit workspace field.",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip the first N dataset items (split long runs across free-tier days).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate at most N items from offset (default: all remaining).",
    )
    parser.add_argument(
        "--merge",
        nargs="+",
        metavar="PATH",
        default=None,
        help="Merge partial results JSONs count-weighted into results.json (offline). "
        "List results.json first to keep rows already scored there.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.merge:
        # Offline path: merging needs no API keys or provider config.
        return run_merge(args.merge)
    if args.offset < 0 or (args.limit is not None and args.limit <= 0):
        raise SystemExit("--offset must be >= 0 and --limit must be > 0")
    Config.validate()
    enable_latency()
    logger.info(f"Starting RAG evaluation (default workspace={args.workspace})")
    eval_dataset = load_eval_dataset(EVAL_DATASET_PATH)
    sliced = args.offset > 0 or args.limit is not None
    if sliced:
        end = None if args.limit is None else args.offset + args.limit
        eval_dataset = eval_dataset[args.offset : end]
        logger.info(
            f"Dataset slice offset={args.offset} limit={args.limit} "
            f"-> {len(eval_dataset)} items"
        )
    samples = build_eval_samples(eval_dataset, workspace=args.workspace)
    failures = [s for s in samples if s.get("generation_error")]
    scores = evaluate_dataset(samples)
    threshold_results = check_thresholds(scores)
    latency = latency_snapshot()
    results_path = RESULTS_PATH
    if sliced:
        results_path = str(
            Path(RESULTS_PATH).with_name(
                f"results_off{args.offset}_n{len(eval_dataset)}.json"
            )
        )
    save_results(
        scores,
        threshold_results,
        per_sample_report(samples),
        args.workspace,
        results_path,
        generation_failure_count=len(failures),
        latency=latency,
    )

    print("\n==============================")
    print("RAG Evaluation Results")
    print("==============================")
    for metric, result in threshold_results.items():
        print(
            f"{metric}: {result['score']:.4f} "
            f"(threshold={result['threshold']}) => {result['status']}"
        )
    if latency["n"]:
        p50 = latency["p50_ms"]
        p95 = latency["p95_ms"]
        print(f"LLM latency p50={p50:.0f}ms p95={p95:.0f}ms (n={latency['n']})")
    if failures:
        print(f"Generation failures excluded from scores: {len(failures)}")
    failed = gates_failed(threshold_results)
    if failed:
        print(f"FAILED gates: {', '.join(failed)}")
        return 1
    print("ALL GATES PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
