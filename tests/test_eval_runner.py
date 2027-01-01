"""RAGAS eval runner helpers — offline, no live API calls.

`ragas.evaluate` and the RAG pipeline are never invoked here; only the pure
score-extraction / threshold-gate / reporting helpers are exercised.
"""

import json

import pandas as pd
import pytest

from eval.eval_runner import (
    THRESHOLDS,
    attach_metric_scores,
    check_thresholds,
    extract_metric_scores,
    gates_failed,
    load_eval_dataset,
    mean_metric_scores,
    merge_results,
    parse_args,
    per_sample_report,
    resolve_metric_column,
    resolve_workspace,
    run_merge,
)


def _frame(**columns) -> pd.DataFrame:
    return pd.DataFrame(columns)


class TestResolveMetricColumn:
    def test_exact_match(self):
        assert resolve_metric_column(["question", "faithfulness"], "faithfulness") == "faithfulness"

    def test_normalised_match_ignores_case_and_separators(self):
        assert (
            resolve_metric_column(["Answer Relevancy"], "answer_relevancy")
            == "Answer Relevancy"
        )

    def test_missing_column_raises_loudly(self):
        with pytest.raises(KeyError, match="not found"):
            resolve_metric_column(["question", "answer"], "context_precision")

    def test_ambiguous_matches_raise(self):
        with pytest.raises(KeyError, match="multiple columns"):
            resolve_metric_column(["Faithfulness", "FAITHFULNESS"], "faithfulness")


class TestExtractMetricScores:
    def test_explicit_per_metric_means(self):
        df = _frame(
            faithfulness=[1.0, 0.5],
            answer_relevancy=[0.8, 0.6],
            unrelated_numeric=[999.0, 999.0],
        )
        scores = extract_metric_scores(df, ["faithfulness", "answer_relevancy"])
        assert scores["faithfulness"] == pytest.approx(0.75)
        assert scores["answer_relevancy"] == pytest.approx(0.7)
        assert "unrelated_numeric" not in scores

    def test_missing_metric_column_raises(self):
        df = _frame(faithfulness=[1.0])
        with pytest.raises(KeyError, match="context_recall"):
            extract_metric_scores(df, ["faithfulness", "context_recall"])

    def test_non_numeric_values_skipped(self):
        df = _frame(context_precision=[0.5, None])
        scores = extract_metric_scores(df, ["context_precision"])
        assert scores["context_precision"] == pytest.approx(0.5)

    def test_column_with_no_numeric_scores_raises(self):
        df = _frame(context_recall=[None, None])
        with pytest.raises(ValueError, match="no numeric scores"):
            extract_metric_scores(df, ["context_recall"])


class TestMeanMetricScores:
    def test_single_frame(self):
        df = _frame(faithfulness=[1.0, 0.0])
        assert mean_metric_scores([df], ["faithfulness"])["faithfulness"] == pytest.approx(0.5)

    def test_count_weighted_mean_across_frames(self):
        cite = _frame(faithfulness=[1.0, 1.0])
        abstain = _frame(faithfulness=[0.0])
        scores = mean_metric_scores([cite, abstain], ["faithfulness"])
        assert scores["faithfulness"] == pytest.approx(2 / 3)

    def test_metric_absent_from_every_frame_is_omitted_not_raised(self):
        """A metric that scored nothing is dropped from the result so the
        metrics that did score survive. It used to raise `KeyError`, which
        discarded all three good metrics because one timed out — the run
        that motivated this produced `no scores computed for metrics:
        ['context_precision']` after 92 evaluations."""
        cite = _frame(faithfulness=[1.0], answer_relevancy=[0.9])
        scores = mean_metric_scores([cite], list(THRESHOLDS))

        assert "context_precision" not in scores
        assert "context_recall" not in scores
        assert scores["faithfulness"] == 1.0
        assert scores["answer_relevancy"] == 0.9

    def test_metric_present_in_at_least_one_frame_is_enough(self):
        cite = _frame(faithfulness=[1.0], context_precision=[0.8])
        abstain = _frame(faithfulness=[0.5])
        scores = mean_metric_scores([cite, abstain], ["faithfulness", "context_precision"])
        assert scores["context_precision"] == pytest.approx(0.8)


class TestAttachMetricScores:
    def test_rows_align_positionally(self):
        samples = [{"answer": "a"}, {"answer": "b"}]
        df = _frame(faithfulness=[1.0, 0.25], context_recall=[0.5, 0.75])
        attach_metric_scores(samples, df, ["faithfulness", "context_recall"])
        assert samples[0]["scores"] == {"faithfulness": 1.0, "context_recall": 0.5}
        assert samples[1]["scores"] == {"faithfulness": 0.25, "context_recall": 0.75}

    def test_absent_metric_recorded_as_null(self):
        samples = [{"answer": "a"}]
        df = _frame(faithfulness=[1.0])
        attach_metric_scores(samples, df, ["faithfulness", "context_precision"])
        assert samples[0]["scores"]["context_precision"] is None

    def test_row_count_mismatch_raises(self):
        samples = [{"answer": "a"}]
        with pytest.raises(ValueError, match="rows"):
            attach_metric_scores(samples, _frame(faithfulness=[1.0, 0.0]), ["faithfulness"])


class TestThresholdGates:
    def test_check_thresholds_pass_and_fail(self):
        results = check_thresholds(
            {"faithfulness": 0.9, "answer_relevancy": 0.5,
             "context_precision": 0.7, "context_recall": 1.0}
        )
        assert results["faithfulness"]["status"] == "PASS"
        assert results["answer_relevancy"]["status"] == "FAIL"
        assert results["context_precision"]["status"] == "PASS"
        assert results["context_recall"]["status"] == "PASS"

    def test_check_thresholds_missing_score_fails_the_gate(self):
        """A metric with no score must FAIL, never pass silently.

        Passing a gate that never ran would be worse than crashing, so
        the run still exits non-zero via `gates_failed`.
        """
        results = check_thresholds({})

        assert all(result["status"] == "FAIL" for result in results.values())
        assert all(result["score"] is None for result in results.values())
        assert set(gates_failed(results)) == set(THRESHOLDS)

    def test_check_thresholds_missing_score_keeps_real_scores(self):
        results = check_thresholds({"faithfulness": 1.0, "answer_relevancy": 0.9})

        assert results["faithfulness"]["status"] == "PASS"
        assert results["context_precision"]["status"] == "FAIL"
        assert results["context_precision"]["score"] is None

    def test_boundary_score_passes(self):
        results = check_thresholds(
            {name: threshold for name, threshold in THRESHOLDS.items()}
        )
        assert all(result["status"] == "PASS" for result in results.values())

    def test_gates_failed_lists_only_failures(self):
        results = check_thresholds(
            {"faithfulness": 0.9, "answer_relevancy": 0.5,
             "context_precision": 0.5, "context_recall": 1.0}
        )
        assert gates_failed(results) == ["answer_relevancy", "context_precision"]

    def test_gates_failed_empty_when_all_pass(self):
        results = check_thresholds(
            {name: threshold for name, threshold in THRESHOLDS.items()}
        )
        assert gates_failed(results) == []


class TestWorkspaceResolution:
    def test_default_workspace(self):
        assert resolve_workspace({"question": "q"}, "academic") == "academic"

    def test_per_sample_override(self):
        item = {"question": "q", "workspace": "legal"}
        assert resolve_workspace(item, "academic") == "legal"

    def test_unknown_workspace_raises(self):
        item = {"question": "q", "workspace": "medical"}
        with pytest.raises(ValueError, match="unknown workspace"):
            resolve_workspace(item, "academic")


class TestPerSampleReport:
    def test_report_contains_scores_and_context_count(self):
        samples = [
            {
                "question": "q1",
                "answer": "a1",
                "contexts": ["c1", "c2"],
                "ground_truth": "gt1",
                "workspace": "academic",
                "class": "cite",
                "scores": {"faithfulness": 1.0},
            },
            {
                "question": "q2",
                "answer": "a2",
                "contexts": [],
                "ground_truth": "gt2",
                "workspace": "legal",
                "class": "abstain",
            },
        ]
        report = per_sample_report(samples)
        assert report[0]["contexts_count"] == 2
        assert report[0]["scores"] == {"faithfulness": 1.0}
        assert report[1]["contexts_count"] == 0
        assert report[1]["scores"] == {}
        assert report[1]["class"] == "abstain"
        assert "contexts" not in report[0]

    def test_report_is_json_serialisable(self):
        samples = [{
            "question": "q", "answer": "a", "contexts": ["c"],
            "ground_truth": "gt", "workspace": "academic", "class": "cite",
            "scores": {"faithfulness": None},
        }]
        json.dumps(per_sample_report(samples))


class TestCliAndDatasetLoading:
    def test_default_workspace_is_academic(self):
        assert parse_args([]).workspace == "academic"

    def test_workspace_flag_parsed(self):
        assert parse_args(["--workspace", "legal"]).workspace == "legal"

    def test_invalid_workspace_rejected(self):
        with pytest.raises(SystemExit):
            parse_args(["--workspace", "medical"])

    def test_offset_limit_defaults(self):
        args = parse_args([])
        assert args.offset == 0
        assert args.limit is None

    def test_offset_limit_parsed(self):
        args = parse_args(["--offset", "58", "--limit", "42"])
        assert args.offset == 58
        assert args.limit == 42

    def test_negative_offset_rejected_before_any_io(self):
        from eval.eval_runner import main
        with pytest.raises(SystemExit):
            main(["--offset", "-1"])

    def test_zero_limit_rejected_before_any_io(self):
        from eval.eval_runner import main
        with pytest.raises(SystemExit):
            main(["--limit", "0"])

    def test_load_eval_dataset_reads_json(self, tmp_path):
        path = tmp_path / "dataset.json"
        path.write_text(json.dumps([{"question": "q", "ground_truth": "gt"}]))
        data = load_eval_dataset(str(path))
        assert data == [{"question": "q", "ground_truth": "gt"}]

    def test_load_eval_dataset_rejects_item_without_question(self, tmp_path):
        path = tmp_path / "dataset.json"
        path.write_text(json.dumps([{"ground_truth": "gt"}]))
        with pytest.raises(ValueError, match="missing 'question'"):
            load_eval_dataset(str(path))


class TestGenerationFailureHandling:
    def test_build_eval_samples_records_failure_and_continues(self, monkeypatch):
        from src.generation.schema import AnswerVerificationError

        import eval.eval_runner as runner

        calls = []

        def fake_run_rag(question, workspace):
            calls.append(question)
            if question == "bad?":
                raise AnswerVerificationError("quote_not_found")
            return {"answer": "a", "contexts": ["c"]}

        monkeypatch.setattr(runner, "run_rag", fake_run_rag)
        dataset = [
            {"question": "bad?", "ground_truth": "gt1"},
            {"question": "good?", "ground_truth": "gt2"},
        ]
        samples = runner.build_eval_samples(dataset, "academic")
        assert len(calls) == 2
        assert samples[0]["answer"] is None
        assert "quote_not_found" in samples[0]["generation_error"]
        assert samples[1]["answer"] == "a"
        assert samples[1]["generation_error"] is None

    def test_evaluate_dataset_excludes_failed_samples(self, monkeypatch):
        import eval.eval_runner as runner

        def fake_evaluate(samples, metrics):
            assert len(samples) == 1
            assert samples[0]["question"] == "good?"
            return pd.DataFrame({metric: [0.9] for metric in metrics})

        monkeypatch.setattr(runner, "evaluate_samples", fake_evaluate)
        good = {
            "question": "good?", "answer": "a", "contexts": ["c"],
            "ground_truth": "gt", "workspace": "academic", "class": "cite",
            "generation_error": None,
        }
        bad = {**good, "question": "bad?", "generation_error": "boom"}
        scores = runner.evaluate_dataset([good, bad])
        assert scores == {metric: pytest.approx(0.9) for metric in THRESHOLDS}


class TestRagasRunConfig:
    """Ragas' default 180s per-sample deadline is too short for a paced
    provider — `context_precision` timed out on every sample and the run
    died with `no scores computed for metrics: ['context_precision']`."""

    def test_timeout_exceeds_ragas_default(self):
        import eval.eval_runner as runner
        import ragas.run_config as rc_mod

        ragas_default = rc_mod.RunConfig().timeout
        config = runner._build_run_config({})

        assert ragas_default == 180
        assert config.timeout > ragas_default
        assert config.timeout == runner.RAGAS_TIMEOUT_S

    def test_single_worker_matches_paced_account(self):
        import eval.eval_runner as runner

        config = runner._build_run_config({})
        assert config.max_workers == 1


class TestJudgeClientBinding:
    """Ragas writes `.temperature` on the judge client before every call, but
    `with_config()` (needed for the latency callback) returns a pydantic
    RunnableBinding with extra="ignore" — the write raises ValueError and every
    metric job dies before reaching the API (2026-12-29 part-A run)."""

    def test_binding_rejects_the_write_ragas_performs(self):
        from langchain_core.language_models.fake_chat_models import FakeListChatModel

        binding = FakeListChatModel(responses=["x"]).with_config(callbacks=[])
        with pytest.raises(ValueError, match="no field"):
            binding.temperature = 0.01

    async def test_bypassed_wrapper_generates_through_the_binding(self):
        from langchain_core.language_models.fake_chat_models import FakeListChatModel
        from langchain_core.prompt_values import StringPromptValue
        from ragas.llms import LangchainLLMWrapper

        binding = FakeListChatModel(responses=["verdict"]).with_config(callbacks=[])
        wrapper = LangchainLLMWrapper(
            binding, bypass_temperature=True, bypass_n=True
        )

        result = await wrapper.agenerate_text(StringPromptValue(text="q"))

        assert result.generations[0][0].text == "verdict"

    def test_get_llm_wires_bypass_flags_and_pins_temperature(self, monkeypatch):
        import eval.eval_runner as runner
        from langchain_core.language_models.fake_chat_models import FakeListChatModel

        class FakeJudge(FakeListChatModel):
            temperature: float | None = 0.7

        fake = FakeJudge(responses=["x"])
        monkeypatch.setattr(runner, "_judge_provider", lambda: None)
        monkeypatch.setattr(runner, "create_langchain_client", lambda p: fake)
        monkeypatch.setattr(runner, "_llm", None)

        wrapper = runner._get_llm()

        assert wrapper.bypass_temperature is True
        assert wrapper.bypass_n is True
        assert wrapper.langchain_llm.bound is fake
        # temperature Ragas would have set (0.01) is pinned on the raw client
        assert fake.temperature == 0.01


def _row(question, scores, cls="cite", generation_error=None):
    return {
        "question": question,
        "answer": "answer",
        "contexts_count": 3,
        "ground_truth": "gt",
        "workspace": "academic",
        "class": cls,
        "generation_error": generation_error,
        "scores": scores,
    }


def _write_report(path, rows, workspace="academic"):
    path.write_text(
        json.dumps(
            {
                "workspace": workspace,
                "metric_scores": {},
                "threshold_results": {},
                "generation_failure_count": sum(
                    1 for row in rows if row.get("generation_error")
                ),
                "per_sample": rows,
            }
        ),
        encoding="utf-8",
    )
    return str(path)


class TestMergeResults:
    def test_partial_runs_combine_count_weighted(self, tmp_path):
        a = _write_report(tmp_path / "a.json", [_row("q1", {"faithfulness": 1.0})])
        b = _write_report(tmp_path / "b.json", [_row("q2", {"faithfulness": 0.0})])

        report = merge_results([a, b])

        assert report["metric_scores"]["faithfulness"] == pytest.approx(0.5)
        assert [row["question"] for row in report["per_sample"]] == ["q1", "q2"]

    def test_duplicate_question_keeps_the_scored_copy(self, tmp_path):
        # results.json carries every row; unscored copies must not win.
        a = _write_report(tmp_path / "a.json", [_row("q1", {})])
        b = _write_report(tmp_path / "b.json", [_row("q1", {"faithfulness": 1.0})])

        report = merge_results([a, b])

        assert report["per_sample"][0]["scores"] == {"faithfulness": 1.0}
        assert report["metric_scores"]["faithfulness"] == pytest.approx(1.0)

    def test_generation_failures_counted_once_across_files(self, tmp_path):
        bad = _row("q1", {}, generation_error="unrepairable")
        a = _write_report(tmp_path / "a.json", [bad])
        b = _write_report(tmp_path / "b.json", [bad])

        report = merge_results([a, b])

        assert report["generation_failure_count"] == 1
        assert len(report["per_sample"]) == 1

    def test_unscored_rows_never_drag_the_mean(self, tmp_path):
        a = _write_report(
            tmp_path / "a.json",
            [_row("q1", {"faithfulness": 1.0}), _row("q2", {})],
        )

        report = merge_results([a])

        assert report["metric_scores"]["faithfulness"] == pytest.approx(1.0)

    def test_missing_metric_everywhere_is_fail_not_crash(self, tmp_path):
        a = _write_report(tmp_path / "a.json", [_row("q1", {"faithfulness": 1.0})])

        report = merge_results([a])

        precision = report["threshold_results"]["context_precision"]
        assert precision["score"] is None
        assert precision["status"] == "FAIL"

    def test_no_rows_raises(self, tmp_path):
        empty = _write_report(tmp_path / "empty.json", [])
        with pytest.raises(ValueError, match="no per_sample rows"):
            merge_results([empty])

    def test_run_merge_writes_output_and_pass_exit(self, tmp_path):
        rows = [
            _row(
                "q1",
                {name: 1.0 for name in THRESHOLDS},
            )
        ]
        src = _write_report(tmp_path / "in.json", rows)
        out = tmp_path / "out.json"

        code = run_merge([src], output_path=str(out))

        assert code == 0
        saved = json.loads(out.read_text(encoding="utf-8"))
        assert saved["metric_scores"]["faithfulness"] == pytest.approx(1.0)
        # percentiles from separate runs cannot merge honestly — omitted
        assert "latency" not in saved

    def test_run_merge_fails_gate_on_low_score(self, tmp_path):
        rows = [_row("q1", {"faithfulness": 0.1})]
        src = _write_report(tmp_path / "in.json", rows)

        code = run_merge([src], output_path=str(tmp_path / "out.json"))

        assert code == 1
