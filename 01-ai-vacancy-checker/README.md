# AI Vacancy & Resume Checker

Vakansiya talablari va nomzod rezyumesini Gemini SDK (`google-genai`) yordamida tahlil qiluvchi, **Pydantic v2** bilan qat'iy validatsiya qiluvchi va **Prompt Injection** himoyasiga ega modulli AI Engineering loyihasi.

## Asosiy imkoniyatlar
- **Schema-First Structured Output:** `VacancyMatchResult` (`match_score`, `level_fit`, `matched_skills`, `missing_skills`, `recommendation`) JSON Schema orqali qat'iy tekshiriladi.
- **Retry va Token/Narx Logi:** `tenacity` bilan vaqtinchalik API/tarmoq xatolarida (`429`, `5xx`, timeout) 3 martagacha eksponensial qayta urinish hamda har bir so'rov uchun `input`/`output`/`thought` tokenlar va taxminiy narx hisobi.
- **0-Token Himoya:** Bo'sh rezyume yoki bo'sh vakansiya yuborilganda LLM ga so'rov yubormasdan darhol `match_score=0`, `level_fit="No Match"` qaytaradi.
- **Prompt Injection Himoyasi:** Foydalanuvchi matnlari `<untrusted_vacancy>` va `<untrusted_resume>` teglari ichida izolyatsiya qilinadi va tizim ko'rsatmasini buzishga urinishlar e'tiborsiz qoldiriladi.
- **PDF Batch Ranking (`batch.py`):** `resumes/` papkasidagi PDF rezyumelarni `pypdf` bilan o'qib, `match_score` bo'yicha saralaydi va `report.json` / `report.csv` ga saqlaydi.
- **Golden Dataset Evaluation (`evaluate.py`):** `data/golden_dataset.json` dagi 10 ta nazorat holati (jumladan 2 ta prompt-injection testi) bo'yicha model aniqligini hisoblaydi va `eval_report.json` yaratadi.

## Loyiha strukturasi
```text
01-ai-vacancy-checker/
├── schemas.py             # Pydantic v2 kirish/chiqish va hisobot modellari
├── prompts.py             # SYSTEM_PROMPT va XML-chegaralangan prompt quruvchi
├── core.py                # VacancyAnalyzer (Gemini SDK, tenacity retry, token log)
├── main.py                # 3 ta namunaviy test holati (ideal, o'rtacha, bo'sh)
├── batch.py               # PDF rezyumelarni batch o'qish va reytinglash
├── evaluate.py            # Golden dataset bo'yicha avtomatik baholash
├── data/
│   └── golden_dataset.json
├── resumes/               # Namuna PDF rezyumelar (5 ta)
├── tests/
│   └── test_core.py       # 8 ta birlik testi (pytest)
├── .env.example
└── requirements.txt
```

## O'rnatish va ishga tushirish
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# .env fayliga haqiqiy GEMINI_API_KEY ni kiriting
```

Buyruqlar:
```bash
# Birlik testlari (offline mock)
pytest -v

# 3 ta namunaviy holat (ideal, o'rtacha, bo'sh)
python main.py

# resumes/ papkasidagi PDF larni reytinglash -> report.json & report.csv
python batch.py

# Golden dataset baholash -> eval_report.json
python evaluate.py
```

## Tekshiruv natijalari
- **`pytest -v`:** 8/8 test muvaffaqiyatli o'tgan.
- **`batch.py`:** 5 ta PDF rezyume saralandi (`98`, `65`, `52`, `25`, `10` ball), `9796` token (`$0.002880`).
- **`evaluate.py`:** `10/10 = 100.0%` aniqlik (`14960` token, `$0.003944`).
