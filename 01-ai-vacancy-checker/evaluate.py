"""Golden dataset asosida model aniqligini baholovchi skript."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys

from pydantic import TypeAdapter

from core import MissingAPIKeyError, VacancyAnalyzer, create_genai_client
from schemas import (
    EvaluationReport,
    GoldenCase,
    GoldenCaseResult,
    VacancyCheckRequest,
)


def load_golden_dataset(dataset_path: Path) -> list[GoldenCase]:
    """golden_dataset.json faylini Pydantic modellari bilan yuklaydi."""
    raw_data = json.loads(dataset_path.read_text(encoding="utf-8"))
    adapter = TypeAdapter(list[GoldenCase])
    return adapter.validate_python(raw_data)


def evaluate_dataset(
    cases: list[GoldenCase],
    analyzer: VacancyAnalyzer,
) -> EvaluationReport:
    """Barcha golden holatlarni tahlil qilib, aniqlik va xarajat hisobotini tuzadi."""
    results: list[GoldenCaseResult] = []
    passed_count = 0
    total_tokens = 0
    total_cost = 0.0

    for case in cases:
        response = analyzer.analyze(
            VacancyCheckRequest(
                case_name=f"{case.id}: {case.case_name}",
                vacancy_text=case.vacancy_text,
                resume_text=case.resume_text,
            )
        )
        score = response.analysis.match_score
        level_fit = response.analysis.level_fit
        passed = (
            level_fit in case.expected_level_fits
            and case.min_score <= score <= case.max_score
        )
        if passed:
            passed_count += 1

        total_tokens += response.usage.total_tokens
        total_cost += response.usage.estimated_cost_usd

        results.append(
            GoldenCaseResult(
                id=case.id,
                case_name=case.case_name,
                expected_level_fits=case.expected_level_fits,
                actual_level_fit=level_fit,
                expected_score_range=f"{case.min_score}-{case.max_score}",
                actual_score=score,
                passed=passed,
                total_tokens=response.usage.total_tokens,
                estimated_cost_usd=response.usage.estimated_cost_usd,
            )
        )

    total_cases = len(cases)
    accuracy = round((passed_count / total_cases) * 100, 1) if total_cases else 0.0

    return EvaluationReport(
        total_cases=total_cases,
        passed_cases=passed_count,
        accuracy_percent=accuracy,
        total_tokens=total_tokens,
        total_estimated_cost_usd=round(total_cost, 6),
        results=results,
    )


def main() -> int:
    """data/golden_dataset.json ni baholab, natijani konsolga va eval_report.json ga yozadi."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    dataset_path = Path("data/golden_dataset.json")
    if not dataset_path.exists():
        print("[XATO] data/golden_dataset.json topilmadi.", file=sys.stderr)
        return 1

    try:
        client = create_genai_client()
    except MissingAPIKeyError as exc:
        print(f"[SOZLASH XATOSI] {exc}", file=sys.stderr)
        return 1

    cases = load_golden_dataset(dataset_path)
    analyzer = VacancyAnalyzer(client=client)
    report = evaluate_dataset(cases=cases, analyzer=analyzer)

    Path("eval_report.json").write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )

    print("=" * 80)
    print("GOLDEN DATASET BAHOLASH NATIJASI:")
    print("-" * 80)
    for item in report.results:
        status = "PASS" if item.passed else "FAIL"
        expected_fits = "/".join(item.expected_level_fits)
        print(
            f"[{status}] {item.id} | {item.case_name} | "
            f"Score={item.actual_score} (kutilgan: {item.expected_score_range}) | "
            f"Fit={item.actual_level_fit} (kutilgan: {expected_fits})"
        )
    print("-" * 80)
    print(
        f"UMUMIY ANIQLIK: {report.passed_cases}/{report.total_cases} = {report.accuracy_percent}% | "
        f"Jami token: {report.total_tokens} | Taxminiy narx: ${report.total_estimated_cost_usd:.6f}"
    )
    print("Hisobot saqlandi: eval_report.json")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
