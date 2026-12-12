---
description: ChromaDB, Hybrid Search va Ragas Evaluation asosida production-ready RAG tizimini bosqichma-bosqich qurish
---

# RAG + Ragas Evaluation Starter Workflow

Ushbu workflow bo'yicha loyihani quyidagi qat'iy tartibda qur. Har bir bosqichdan keyin terminalda tekshiruv o'tkaz.

## 1. Loyiha strukturasi va muhitni sozlash
Quyidagi modulli papka strukturasini yarat:
- `data/raw/` — namuna hujjatlar (kamida 2–3 ta `.md` yoki `.pdf` fayl).
- `schemas.py` — Pydantic modellari (`DocumentChunk`, `RAGResponse`, `EvalResult`).
- `ingest.py` — hujjatlarni o'qish, bo'laklash (chunking) va ChromaDB ga saqlash.
- `retriever.py` — vektorli qidiruv (ChromaDB) + BM25 (Hybrid Search) va reranking.
- `generator.py` — topilgan kontekst asosida manbali (citation) javob yaratish.
- `evaluate.py` — `golden_dataset.json` asosida Ragas baholash skripti.
- `main.py` — CLI yoki tezkor sinov nuqtasi.
- `.env.example` va `requirements.txt` (`chromadb`, `pydantic`, `tenacity`, `ragas`, `datasets`, `rank_bm25`, `pypdf`, `python-dotenv`, `openai` yoki `google-genai`).

Virtual muhitda kutubxonalarni o'rnat va `.env` fayli mavjudligini tekshir.

## 2. Sxema birinchi (Schema-First: `schemas.py`)
Chiqish ma'lumotlari uchun qat'iy Pydantic modellarini yoz:
- `SourceCitation`: `source_file: str`, `page_or_section: str`, `quote: str`.
- `RAGResponse`: `answer: str`, `citations: list[SourceCitation]`, `is_grounded: bool` (kontekstda javob topilganmi).
- Agar kontekstda javob bo'lmasa, model gallyutsinatsiya qilmasdan `"Ma'lumot topilmadi"` va `is_grounded=False` qaytarishi shart.

## 3. Ma'lumotlarni yuklash va indekslash (`ingest.py`)
- `data/raw/` ichidagi hujjatlarni o'qi (agar fayl bo'lmasa, sinov uchun 2 ta texnik `.md` hujjat yarat).
- Matnni ~400–500 tokenli bo'laklarga (50 token overlap bilan) ajrat.
- Har bir bo'lakka `metadata` (`source_file`, `chunk_id`, `page`) biriktir.
- Embeddinglarni hisoblab, lokal `chroma_db/` papkasida saqlanadigan (persistent) `ChromaDB` kolleksiyasiga yoz.
- Terminalda `python ingest.py` ni ishga tushirib, saqlangan bo'laklar sonini logda ko'rsat.

## 4. Qidiruv va Javob yaratish (`retriever.py`, `generator.py`)
- `retriever.py`: Foydalanuvchi savoli bo'yicha ChromaDB dan `Top-K` (masalan, 5 ta) bo'lakni tortib ol. Kalit so'zlar aniqligi uchun `rank_bm25` bilan Hybrid Search (Reciprocal Rank Fusion) qo'sh.
- `generator.py`: Faqat `retriever.py` qaytargan kontekst asosida `RAGResponse` sxemasida javob qaytar. API chaqiruvlarida `tenacity` (retry) va token sarfi logi bo'lsin.

## 5. Avtomatik baholash (`evaluate.py`)
- `data/golden_dataset.json` faylini yarat (kamida 5–10 ta real savol, kutilgan `ground_truth` javob va 1–2 ta hujjatda yo'q "tuzoq" savol).
- `evaluate.py` da RAG tizimini barcha savollardan o'tkazib, `Ragas` yordamida quyidagi metrikalarni hisobla:
  - `faithfulness` (javob kontekstga sodiqligi)
  - `answer_relevancy` (javob savolga mosligi)
  - `context_recall` (kerakli bo'lak topilganligi)
- Natijalarni jadval ko'rinishida konsolga va `eval_report.json` fayliga saqla.

## 6. Yakuniy tekshiruv
1. `python main.py` orqali 2 ta savolni (1 ta hujjatda bor, 1 ta hujjatda yo'q) sinab ko'r va JSON natijani tekshir.
2. `python evaluate.py` ni ishga tushir va Ragas ko'rsatkichlarini hisobot sifatida taqdim et.
3. Agar biron bosqichda xato chiqsa, sababini aniqlab o'zing tuzat va qayta tekshir.
