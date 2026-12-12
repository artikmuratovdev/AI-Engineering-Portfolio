# AI Engineering Starter Rules
- Har doim modulli struktura ishlat: `schemas.py`, `prompts.py`, `core.py`, `main.py`.
- Barcha LLM chiqishlari qat'iy `Pydantic` modellari bilan validatsiya qilinsin.
- API kalitlarni hech qachon kodga yozma — faqat `.env` va `python-dotenv` ishlat.
- Har bir tashqi API chaqiruvida `tenacity` orqali retry va token/narx logi bo'lsin.
- Kod yozgandan so'ng terminalda `python main.py` yoki `pytest` bilan ishga tushirib tekshir.
