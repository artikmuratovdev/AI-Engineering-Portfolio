"""Vakansiya va rezyume tahlilchisi uchun Pydantic v2 sxemalari."""

from typing import Literal
from pydantic import BaseModel, Field, field_validator


LevelFit = Literal["Strong Fit", "Partial Fit", "Weak Fit", "No Match"]


class VacancyCheckRequest(BaseModel):
    """Tahlil uchun kirish ma'lumotlari modeli."""

    case_name: str = Field(..., min_length=1, description="Test yoki nomzod holati nomi.")
    vacancy_text: str = Field(..., description="Vakansiya talablari va tavsifi.")
    resume_text: str = Field(..., description="Nomzod rezyumesi matni.")

    @field_validator("case_name", "vacancy_text", "resume_text", mode="before")
    @classmethod
    def _normalize_whitespace(cls, value: object) -> str:
        """Matn qiymatlarini satrga aylantirib, chetki bo'shliqlarni tozalaydi."""
        if value is None:
            return ""
        if not isinstance(value, str):
            raise TypeError("Matn maydoni str turida bo'lishi kerak.")
        return value.strip()


class VacancyMatchResult(BaseModel):
    """LLM chiqishini qat'iy validatsiya qiluvchi natija modeli."""

    match_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Nomzodning vakansiyaga moslik foizi (0 dan 100 gacha).",
    )
    level_fit: LevelFit = Field(
        ...,
        description="Daraja bo'yicha moslik toifasi.",
    )
    matched_skills: list[str] = Field(
        default_factory=list,
        description="Vakansiya talablariga mos kelgan ko'nikmalar.",
    )
    missing_skills: list[str] = Field(
        default_factory=list,
        description="Vakansiyada talab qilingan, ammo rezyumeda yo'q ko'nikmalar.",
    )
    recommendation: str = Field(
        ...,
        min_length=1,
        description="Qisqa va amaliy HR tavsiyasi (o'zbek tilida).",
    )


class TokenUsageLog(BaseModel):
    """LLM chaqiruvi uchun token va taxminiy narx hisoboti."""

    model: str
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    thought_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)


class VacancyAnalysisResponse(BaseModel):
    """Tahlil natijasi va token logini birlashtiruvchi javob modeli."""

    case_name: str
    analysis: VacancyMatchResult
    usage: TokenUsageLog


class RankedCandidate(BaseModel):
    """Batch PDF tahlilida reytinglangan bitta nomzod natijasi."""

    rank: int = Field(..., ge=1)
    file_name: str
    match_score: int = Field(..., ge=0, le=100)
    level_fit: LevelFit
    matched_skills: list[str]
    missing_skills: list[str]
    recommendation: str
    total_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)


class BatchRankingReport(BaseModel):
    """resumes/ papkasidagi barcha PDF rezyumelar bo'yicha yakuniy reyting hisoboti."""

    vacancy_summary: str
    total_candidates: int = Field(..., ge=0)
    total_tokens: int = Field(..., ge=0)
    total_estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    candidates: list[RankedCandidate]


class GoldenCase(BaseModel):
    """Golden datasetdagi bitta baholash test juftligi."""

    id: str = Field(..., min_length=1)
    case_name: str = Field(..., min_length=1)
    vacancy_text: str
    resume_text: str
    expected_level_fits: list[LevelFit] = Field(..., min_length=1)
    min_score: int = Field(..., ge=0, le=100)
    max_score: int = Field(..., ge=0, le=100)


class GoldenCaseResult(BaseModel):
    """Golden datasetdagi bitta holat bo'yicha model baholash natijasi."""

    id: str
    case_name: str
    expected_level_fits: list[LevelFit]
    actual_level_fit: LevelFit
    expected_score_range: str
    actual_score: int = Field(..., ge=0, le=100)
    passed: bool
    total_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)


class EvaluationReport(BaseModel):
    """Golden dataset bo'yicha umumiy aniqlik va xarajat hisoboti."""

    total_cases: int = Field(..., ge=0)
    passed_cases: int = Field(..., ge=0)
    accuracy_percent: float = Field(..., ge=0.0, le=100.0)
    total_tokens: int = Field(default=0, ge=0)
    total_estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    results: list[GoldenCaseResult]
