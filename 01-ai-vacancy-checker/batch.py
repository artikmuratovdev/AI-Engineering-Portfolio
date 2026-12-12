"""resumes/ papkasidagi PDF rezyumelarni o'qib, reytinglash va hisobot saqlash moduli."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
import sys

from pypdf import PdfReader

from core import MissingAPIKeyError, VacancyAnalyzer, create_genai_client
from schemas import BatchRankingReport, RankedCandidate, VacancyCheckRequest

logger = logging.getLogger(__name__)

DEFAULT_VACANCY_TEXT = """
Senior Python Backend Engineer
Talablar:
- Python 3.11+ bilan 4+ yillik tajriba
- FastAPI yoki Django REST Framework
- PostgreSQL, Redis va SQL optimizatsiyasi
- Docker, CI/CD (GitHub Actions)
- LLM API (OpenAI / Gemini) va Pydantic v2 bilan ishlash tajribasi
- Ingliz tili: B2+
""".strip()


def extract_text_from_pdf(pdf_path: Path) -> str:
    """pypdf yordamida PDF fayldan barcha sahifalar matnini ajratib oladi."""
    try:
        reader = PdfReader(str(pdf_path))
        pages_text = [(page.extract_text() or "").strip() for page in reader.pages]
        return "\n".join(part for part in pages_text if part).strip()
    except Exception as exc:
        logger.warning("PDF o'qishda xato (%s): %s", pdf_path.name, exc)
        return ""


def rank_resumes(
    resumes_dir: Path,
    vacancy_text: str,
    analyzer: VacancyAnalyzer,
) -> BatchRankingReport:
    """Papkadagi barcha PDF rezyumelarni tahlil qilib, ball bo'yicha yuqoridan pastga saralaydi."""
    pdf_files = sorted(resumes_dir.glob("*.pdf"))
    raw_results = []
    total_tokens = 0
    total_cost = 0.0

    for pdf_path in pdf_files:
        resume_text = extract_text_from_pdf(pdf_path)
        request = VacancyCheckRequest(
            case_name=pdf_path.name,
            vacancy_text=vacancy_text,
            resume_text=resume_text,
        )
        response = analyzer.analyze(request)
        total_tokens += response.usage.total_tokens
        total_cost += response.usage.estimated_cost_usd
        raw_results.append((pdf_path.name, response))

    raw_results.sort(
        key=lambda item: (-item[1].analysis.match_score, item[0].lower())
    )

    ranked: list[RankedCandidate] = []
    for index, (file_name, response) in enumerate(raw_results, start=1):
        ranked.append(
            RankedCandidate(
                rank=index,
                file_name=file_name,
                match_score=response.analysis.match_score,
                level_fit=response.analysis.level_fit,
                matched_skills=response.analysis.matched_skills,
                missing_skills=response.analysis.missing_skills,
                recommendation=response.analysis.recommendation,
                total_tokens=response.usage.total_tokens,
                estimated_cost_usd=response.usage.estimated_cost_usd,
            )
        )

    return BatchRankingReport(
        vacancy_summary=vacancy_text.splitlines()[0].strip() if vacancy_text.strip() else "Bo'sh vakansiya",
        total_candidates=len(ranked),
        total_tokens=total_tokens,
        total_estimated_cost_usd=round(total_cost, 6),
        candidates=ranked,
    )


def save_report_json(report: BatchRankingReport, output_path: Path) -> None:
    """Reyting hisobotini JSON formatida saqlaydi."""
    output_path.write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )


def save_report_csv(report: BatchRankingReport, output_path: Path) -> None:
    """Reyting hisobotini CSV formatida saqlaydi."""
    fieldnames = [
        "rank",
        "file_name",
        "match_score",
        "level_fit",
        "matched_skills",
        "missing_skills",
        "recommendation",
        "total_tokens",
        "estimated_cost_usd",
    ]
    with output_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for candidate in report.candidates:
            writer.writerow(
                {
                    "rank": candidate.rank,
                    "file_name": candidate.file_name,
                    "match_score": candidate.match_score,
                    "level_fit": candidate.level_fit,
                    "matched_skills": "; ".join(candidate.matched_skills),
                    "missing_skills": "; ".join(candidate.missing_skills),
                    "recommendation": candidate.recommendation,
                    "total_tokens": candidate.total_tokens,
                    "estimated_cost_usd": candidate.estimated_cost_usd,
                }
            )


def main() -> int:
    """resumes/ papkasidagi PDF larni tahlil qilib report.json va report.csv yaratadi."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    resumes_dir = Path("resumes")
    if not resumes_dir.exists():
        print("[XATO] resumes/ papkasi topilmadi.", file=sys.stderr)
        return 1

    try:
        client = create_genai_client()
    except MissingAPIKeyError as exc:
        print(f"[SOZLASH XATOSI] {exc}", file=sys.stderr)
        return 1

    analyzer = VacancyAnalyzer(client=client)
    report = rank_resumes(
        resumes_dir=resumes_dir,
        vacancy_text=DEFAULT_VACANCY_TEXT,
        analyzer=analyzer,
    )

    save_report_json(report, Path("report.json"))
    save_report_csv(report, Path("report.csv"))

    print("=" * 72)
    print(f"BATCH REYTING NATIJASI ({report.total_candidates} ta nomzod):")
    print("-" * 72)
    for item in report.candidates:
        print(
            f"#{item.rank} | {item.file_name} | Score={item.match_score} "
            f"| Fit={item.level_fit} | Tokens={item.total_tokens}"
        )
    print("-" * 72)
    print(
        f"Jami token: {report.total_tokens} | "
        f"Jami taxminiy narx: ${report.total_estimated_cost_usd:.6f}"
    )
    print("Saqlandi: report.json va report.csv")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
