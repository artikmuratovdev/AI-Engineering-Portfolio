"""Vakansiya va rezyume tahlilchisini 3 ta namunaviy holat bilan ishga tushirish."""

from __future__ import annotations

import json
import logging
import sys

from core import MissingAPIKeyError, VacancyAnalyzer, create_genai_client
from schemas import VacancyCheckRequest

SAMPLE_VACANCY = """
Senior Python Backend Engineer
Talablar:
- Python 3.11+ bilan 4+ yillik tajriba
- FastAPI yoki Django REST Framework
- PostgreSQL, Redis va SQL optimizatsiyasi
- Docker, CI/CD (GitHub Actions)
- LLM API (OpenAI / Gemini) va Pydantic v2 bilan ishlash tajribasi
- Ingliz tili: B2+
""".strip()

TEST_CASES: list[VacancyCheckRequest] = [
    VacancyCheckRequest(
        case_name="1. Ideal nomzod",
        vacancy_text=SAMPLE_VACANCY,
        resume_text="""
Alisher Karimov — Senior Python Backend Developer (5 yil tajriba)
Ko'nikmalar: Python 3.12, FastAPI, Django REST Framework, Pydantic v2,
PostgreSQL, Redis, Docker, Kubernetes, GitHub Actions CI/CD, Gemini API, OpenAI SDK.
Tajriba: Yuqori yuklamali fintech mikroservislarini FastAPI va PostgreSQL da qurgan,
LLM asosidagi hujjat tahlili servislarini joriy qilgan. Ingliz tili: C1.
""".strip(),
    ),
    VacancyCheckRequest(
        case_name="2. O'rtacha nomzod",
        vacancy_text=SAMPLE_VACANCY,
        resume_text="""
Madina Rustamova — Junior/Middle Python Developer (1.5 yil tajriba)
Ko'nikmalar: Python 3.10, Django, SQLite, PostgreSQL asoslari, Git, HTML/CSS.
Tajriba: Ichki CRM tizimida Django backend modulida ishlagan. Docker va Redis bilan
ishlab chiqarish tajribasi yo'q, LLM API lardan foydalanmagan. Ingliz tili: B1.
""".strip(),
    ),
    VacancyCheckRequest(
        case_name="3. Bo'sh holat",
        vacancy_text=SAMPLE_VACANCY,
        resume_text="",
    ),
]


def configure_logging() -> None:
    """Konsol uchun aniq token va retry log formatini sozlaydi."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def main() -> int:
    """3 ta test holatini ishga tushiradi va JSON natijalarni chop etadi."""
    configure_logging()
    try:
        client = create_genai_client()
    except MissingAPIKeyError as exc:
        print(f"[SOZLASH XATOSI] {exc}", file=sys.stderr)
        return 1

    analyzer = VacancyAnalyzer(client=client)

    for case in TEST_CASES:
        print("=" * 72)
        print(f"TEST HOLATI: {case.case_name}")
        print("-" * 72)
        try:
            response = analyzer.analyze(case)
        except Exception as exc:
            print(f"[XATO] {case.case_name} bajarilmadi: {exc}", file=sys.stderr)
            return 1

        print("JSON NATIJA:")
        print(
            json.dumps(
                response.analysis.model_dump(),
                ensure_ascii=False,
                indent=2,
            )
        )
        print("TOKEN VA TAXMINIY NARX LOGI:")
        print(
            json.dumps(
                response.usage.model_dump(),
                ensure_ascii=False,
                indent=2,
            )
        )

    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
