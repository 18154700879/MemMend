"""Shared utilities for memory system adapters."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping

from tqdm import tqdm

from agents_memory.evaluation import (
    compute_f1,
    evaluate_longmemeval,
    evaluate_with_judge,
)
from agents_memory.gateway import redact_credentials
from agents_memory.locomo import CATEGORY_NAMES as _DEFAULT_CATEGORIES


async def _qa_results_async(
    conv: dict,
    answer_fn,
    run_judge: bool,
    category_names: dict | None = None,
    judge_fn: str | None = None,
    answer_concurrency: int = 1,
    judge_concurrency: int = 1,
    on_result=None,
    answer_with_question_id: bool = False,
) -> list[dict]:
    """Evaluate all QA pairs for a conversation.

    Accepts both sync and async answer_fn -- dispatches accordingly.
    When requested, pass the stable question_id as a keyword to distinguish
    repeated question text. Reference answers and labels stay in the scorer.

    Parameters
    ----------
    judge_fn : str | None
        Which judge to use.  ``"longmemeval"`` uses the native LongMemEval
        binary-accuracy judge (matching the ICLR 2025 paper prompts).
        ``None`` (default) uses the generic 3-dimension judge.
    """
    if not isinstance(answer_concurrency, int) or answer_concurrency < 1:
        raise ValueError("answer_concurrency must be a positive integer")
    if not isinstance(judge_concurrency, int) or judge_concurrency < 1:
        raise ValueError("judge_concurrency must be a positive integer")

    cats = category_names or _DEFAULT_CATEGORIES
    is_async = asyncio.iscoroutinefunction(answer_fn)
    qa_pairs = conv.get("qa", [])
    sample_id = conv.get("sample_id", "unknown")
    answer_started = time.monotonic()
    answer_progress = (
        tqdm(total=len(qa_pairs), desc="    Reader", unit="QA", leave=False)
        if answer_concurrency > 1
        else None
    )

    async def answer_one(index: int, qa: dict) -> tuple[int, object | None, str | None]:
        question = qa.get("question", "")
        async with semaphore:
            try:
                answer_kwargs = {"question_id": qa.get("question_id", "")} if answer_with_question_id else {}
                if is_async:
                    predicted = await answer_fn(question, **answer_kwargs)
                else:
                    predicted = await asyncio.to_thread(answer_fn, question, **answer_kwargs)
                outcome = (index, predicted, None)
            except Exception as err:
                outcome = (index, None, redact_credentials(str(err)))
            if answer_progress is not None:
                answer_progress.update(1)
                elapsed = max(time.monotonic() - answer_started, 1e-9)
                answer_progress.set_postfix_str(
                    f"RPM={answer_progress.n * 60 / elapsed:.1f}"
                )
            return outcome

    def score_one(
        outcome: tuple[int, object | None, str | None],
        qa: dict,
        results: list[dict],
        *,
        run_row_judge: bool = True,
    ) -> dict:
        i, predicted, answer_error = outcome
        question = qa.get("question", "")
        ground_truth = qa.get("answer", "")
        category = qa.get("category", 0)
        question_id = qa.get("question_id", "")

        if answer_error is not None:
            print(f"    Error on Q{i}: {answer_error}")
            return {
                "sample_id": sample_id,
                "question_id": question_id,
                "question": question,
                "ground_truth": ground_truth,
                "predicted": None,
                "category": category,
                "category_name": cats.get(category, str(category)),
                "f1": None,
                "answer_status": "error",
                "answer_error": answer_error,
            }

        diagnostics = None
        if isinstance(predicted, Mapping):
            diagnostics = predicted.get("answer_diagnostics")
            predicted = predicted.get("answer")
        if not isinstance(predicted, str):
            raise TypeError("answer_fn must return a string or mapping with string answer")

        f1 = compute_f1(predicted, ground_truth)
        row = {
            "sample_id": sample_id,
            "question_id": question_id,
            "question": question,
            "ground_truth": ground_truth,
            "predicted": predicted,
            "category": category,
            "category_name": cats.get(category, str(category)),
            "f1": f1,
            "answer_status": "ok",
        }
        if isinstance(diagnostics, Mapping):
            row["answer_diagnostics"] = dict(diagnostics)
        if run_judge and run_row_judge:
            if judge_fn == "longmemeval":
                row.update(evaluate_longmemeval(
                    question, ground_truth, predicted,
                    category=str(category),
                    question_id=question_id,
                ))
            else:
                row.update(evaluate_with_judge(
                    question, ground_truth, predicted,
                ))
        if i % 20 == 0:
            scored = [item["f1"] for item in results if item.get("f1") is not None]
            scored.append(f1)
            print(
                f"    QA {i}/{len(qa_pairs)} - F1={f1:.3f}, "
                f"running F1={sum(scored) / len(scored):.3f}"
            )
        return row

    semaphore = asyncio.Semaphore(answer_concurrency)
    results = []

    def append_result(outcome, qa) -> None:
        row = score_one(outcome, qa, results)
        results.append(row)
        if on_result is not None:
            on_result(row)

    if answer_concurrency == 1 and judge_concurrency == 1:
        for index, qa in enumerate(qa_pairs, 1):
            outcome = await answer_one(index, qa)
            append_result(outcome, qa)
        return results

    try:
        answer_outcomes = await asyncio.gather(
            *(answer_one(index, qa) for index, qa in enumerate(qa_pairs, 1))
        )
    finally:
        if answer_progress is not None:
            answer_progress.close()

    base_rows = [
        score_one(outcome, qa, [], run_row_judge=False)
        for outcome, qa in zip(answer_outcomes, qa_pairs, strict=True)
    ]
    judge_progress = (
        tqdm(total=len(qa_pairs), desc="    Judge", unit="QA", leave=False)
        if run_judge
        else None
    )
    judge_semaphore = asyncio.Semaphore(judge_concurrency)

    async def finish_row(index: int, qa: dict, row: dict) -> tuple[int, dict]:
        if run_judge and row.get("answer_status") == "ok":
            async with judge_semaphore:
                if judge_fn == "longmemeval":
                    judged = await asyncio.to_thread(
                        evaluate_longmemeval,
                        qa.get("question", ""),
                        qa.get("answer", ""),
                        row["predicted"],
                        category=str(qa.get("category", 0)),
                        question_id=qa.get("question_id", ""),
                    )
                else:
                    judged = await asyncio.to_thread(
                        evaluate_with_judge,
                        qa.get("question", ""),
                        qa.get("answer", ""),
                        row["predicted"],
                    )
            row.update(judged)
        return index, row

    tasks = [
        asyncio.create_task(finish_row(index, qa, row))
        for index, (qa, row) in enumerate(zip(qa_pairs, base_rows, strict=True))
    ]
    ordered_results: list[dict | None] = [None] * len(tasks)
    try:
        for task in asyncio.as_completed(tasks):
            index, row = await task
            ordered_results[index] = row
            if on_result is not None:
                on_result(row)
            if judge_progress is not None:
                judge_progress.update(1)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    finally:
        if judge_progress is not None:
            judge_progress.close()

    return [row for row in ordered_results if row is not None]


def _qa_results(
    conv: dict,
    answer_fn,
    run_judge: bool,
    category_names: dict | None = None,
    judge_fn: str | None = None,
    answer_concurrency: int = 1,
    judge_concurrency: int = 1,
    on_result=None,
    answer_with_question_id: bool = False,
) -> list[dict]:
    """Sync wrapper around _qa_results_async."""
    return asyncio.run(
        _qa_results_async(
            conv,
            answer_fn,
            run_judge,
            category_names=category_names,
            judge_fn=judge_fn,
            answer_concurrency=answer_concurrency,
            judge_concurrency=judge_concurrency,
            on_result=on_result,
            answer_with_question_id=answer_with_question_id,
        )
    )


def run_async(async_fn):
    """Wrap an async adapter into the sync signature the runner expects."""
    def wrapper(
        conv, llm_model, run_judge,
        category_names=None, judge_fn=None,
    ):
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(
                async_fn(
                    conv, llm_model, run_judge,
                    category_names=category_names,
                    judge_fn=judge_fn,
                )
            )
        finally:
            loop.close()
    wrapper.__doc__ = async_fn.__doc__
    return wrapper
