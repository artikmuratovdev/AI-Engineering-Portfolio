"""Vakansiya va rezyume tahlilchisining asosiy moduli (Gemini SDK + Tenacity + Token/Narx logi)."""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from dotenv import load_dotenv
from google import genai
from pydantic import ValidationError
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from prompts import SYSTEM_PROMPT, build_user_prompt
from schemas import (
    TokenUsageLog,
    VacancyAnalysisResponse,
    VacancyCheckRequest,
    VacancyMatchResult,
)

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
# 1M token uchun standart taxminiy narx (USD). Aniq tarif uchun .env orqali sozlash mumkin.
DEFAULT_INPUT_COST_PER_1M = float(os.getenv("GEMINI_INPUT_COST_PER_1M", "0.15"))
DEFAULT_OUTPUT_COST_PER_1M = float(os.getenv("GEMINI_OUTPUT_COST_PER_1M", "0.60"))

RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
RETRYABLE_ERROR_NAMES = frozenset(
    {
        "APIConnectionError",
        "APITimeoutError",
        "RateLimitError",
        "InternalServerError",
        "ServiceUnavailableError",
    }
)


class MissingAPIKeyError(RuntimeError):
    """GEMINI_API_KEY yoki GOOGLE_API_KEY topilmaganda ko'tariladigan xato."""


def _is_retryable_error(exc: BaseException) -> bool:
    """Faqat vaqtinchalik tarmoq/API/validatsiya xatolarida qayta urinishga ruxsat beradi."""
    if isinstance(exc, MissingAPIKeyError):
        return False
    if isinstance(exc, (TimeoutError, ConnectionError, ValidationError)):
        return True
    if type(exc).__name__ in RETRYABLE_ERROR_NAMES:
        return True
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    return isinstance(status_code, int) and status_code in RETRYABLE_STATUS_CODES


def _resolve_api_key() -> str:
    """Muhit o'zgaruvchilaridan API kalitni xavfsiz o'qiydi."""
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise MissingAPIKeyError(
            "GEMINI_API_KEY topilmadi. `.env.example` dan `.env` yarating va "
            "haqiqiy API kalitingizni kiriting."
        )
    return api_key


def create_genai_client() -> genai.Client:
    """Google GenAI mijozini yaratadi."""
    api_key = _resolve_api_key()
    return genai.Client(api_key=api_key)


def _extract_usage_log(
    usage: Any,
    model: str,
    input_cost_per_1m: float = DEFAULT_INPUT_COST_PER_1M,
    output_cost_per_1m: float = DEFAULT_OUTPUT_COST_PER_1M,
) -> TokenUsageLog:
    """Interaction javobidan token soni va taxminiy narxni hisoblaydi."""
    input_tokens = int(getattr(usage, "total_input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "total_output_tokens", 0) or 0)
    thought_tokens = int(getattr(usage, "total_thought_tokens", 0) or 0)
    total_tokens = int(
        getattr(usage, "total_tokens", 0)
        or (input_tokens + output_tokens + thought_tokens)
    )

    billable_output_tokens = output_tokens + thought_tokens
    estimated_cost = round(
        (input_tokens / 1_000_000) * input_cost_per_1m
        + (billable_output_tokens / 1_000_000) * output_cost_per_1m,
        6,
    )

    return TokenUsageLog(
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thought_tokens=thought_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=estimated_cost,
    )


class VacancyAnalyzer:
    """Vakansiya va rezyumeni Gemini SDK orqali tahlil qiluvchi sinf."""

    def __init__(
        self,
        client: Optional[genai.Client] = None,
        model: Optional[str] = None,
    ) -> None:
        self.client = client
        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)

    def _get_client(self) -> genai.Client:
        if self.client is None:
            self.client = create_genai_client()
        return self.client

    @retry(
        retry=retry_if_exception(_is_retryable_error),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _call_llm(self, request: VacancyCheckRequest) -> Any:
        """Gemini Interactions API ga retry mexanizmi bilan so'rov yuboradi."""
        client = self._get_client()
        interaction = client.interactions.create(
            model=self.model,
            system_instruction=SYSTEM_PROMPT,
            input=build_user_prompt(request),
            generation_config={"thinking_level": "low"},
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": VacancyMatchResult.model_json_schema(),
            },
        )
        if not getattr(interaction, "output_text", None):
            raise ValueError("LLM bo'sh javob qaytardi.")
        return interaction

    def _empty_input_response(self, request: VacancyCheckRequest) -> VacancyAnalysisResponse:
        """Bo'sh vakansiya yoki rezyume uchun LLM chaqirmasdan 0-token natija qaytaradi."""
        if not request.vacancy_text and not request.resume_text:
            recommendation = (
                "Vakansiya va rezyume matnlari bo'sh bo'lgani sababli tahlil o'tkazilmadi."
            )
        elif not request.resume_text:
            recommendation = (
                "Nomzod rezyumesi bo'sh bo'lgani sababli LLM chaqirilmadi. "
                "Iltimos, rezyume matnini kiriting."
            )
        else:
            recommendation = (
                "Vakansiya matni bo'sh bo'lgani sababli LLM chaqirilmadi. "
                "Iltimos, vakansiya talablarini kiriting."
            )

        result = VacancyMatchResult(
            match_score=0,
            level_fit="No Match",
            matched_skills=[],
            missing_skills=[],
            recommendation=recommendation,
        )
        usage_log = TokenUsageLog(model=self.model)
        logger.info(
            "Case='%s' | Skipped LLM (empty input) | Total=0 | EstCost=$0.000000",
            request.case_name,
        )
        return VacancyAnalysisResponse(
            case_name=request.case_name,
            analysis=result,
            usage=usage_log,
        )

    def analyze(self, request: VacancyCheckRequest) -> VacancyAnalysisResponse:
        """Nomzod va vakansiyani tahlil qilib, Pydantic model va token logini qaytaradi."""
        if not request.vacancy_text or not request.resume_text:
            return self._empty_input_response(request)

        interaction = self._call_llm(request)
        result = VacancyMatchResult.model_validate_json(interaction.output_text)
        usage_log = _extract_usage_log(
            getattr(interaction, "usage", None),
            model=self.model,
        )

        logger.info(
            "Case='%s' | Model=%s | Input=%d | Output=%d | Thought=%d | Total=%d | EstCost=$%.6f",
            request.case_name,
            usage_log.model,
            usage_log.input_tokens,
            usage_log.output_tokens,
            usage_log.thought_tokens,
            usage_log.total_tokens,
            usage_log.estimated_cost_usd,
        )

        return VacancyAnalysisResponse(
            case_name=request.case_name,
            analysis=result,
            usage=usage_log,
        )
