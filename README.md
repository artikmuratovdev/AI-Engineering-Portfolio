# AI Engineering Portfolio

Production-ready LLM, RAG va Agentic AI muhandisligi bo'yicha amaliy loyihalar to'plami.

## Loyihalar

| # | Loyiha | Texnologiyalar | Holat |
|---|---|---|---|
| 01 | [AI Vacancy & Resume Checker](./01-ai-vacancy-checker) | Python, Pydantic v2, Gemini SDK (`google-genai`), Tenacity, `pypdf`, Pytest | Tayyor |
| 02 | RAG + Hybrid Search + Ragas Evaluation *(rejalashtirilgan)* | ChromaDB, `rank_bm25`, RRF, Ragas | Rejada |
| 03 | Multi-Agent Workflows *(rejalashtirilgan)* | Tool calling, Agent orchestration | Rejada |

## 1-loyiha qisqacha (`01-ai-vacancy-checker`)
- **Schema-First:** Barcha LLM chiqishlari Pydantic v2 (`VacancyMatchResult`) bilan qat'iy validatsiya qilinadi.
- **Ishonchlilik:** `tenacity` bilan eksponensial retry, `.env` orqali xavfsiz kalit boshqaruvi va 0-token bo'sh kirish himoyasi.
- **Xavfsizlik va Sifat:** XML-chegaralangan Prompt Injection himoyasi, `pypdf` batch PDF reyting (`report.json`, `report.csv`), 10 holatli Golden Dataset baholash (`10/10 = 100.0%`) va 8 ta `pytest` birlik testi.
