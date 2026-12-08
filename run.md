# Run Guide — HR Policy Assistant (`AZ4C-CAMPUS-L4-hr-assistant-starter`)

## 1. Project Context
* **Repository / Root:** `E:\Projects\AZ4C-CAMPUS-L4-hr-assistant-starter`
* **Virtual Environment:** `.hrassist` (Windows PowerShell)
* **Entrypoint:** `assistant/qa.py` -> `answer(question: str) -> {"answer": str, "section": str | None}`
* **Retrieval Module:** `assistant/retriever.py` (`parse_handbook_sections`, `retrieve_top_sections`, `tokenize`)
* **Handbook Source:** `$HANDBOOK_PATH` if set, otherwise `data/handbook.md` (generated via `data/generate.py`)
* **Test Suite:** `tests/test_qa.py` and `tests/test_sample.py`

## 2. Activate `.hrassist` & Run Tests
```powershell
cd E:\Projects\AZ4C-CAMPUS-L4-hr-assistant-starter
.\.hrassist\Scripts\Activate.ps1
python -m pytest -v
```

## 3. Run Interactive Queries
```powershell
python -c "from assistant import answer; print(answer('Can I work from home on Friday?'))"
python -c "from assistant import answer; print(answer('Does the company pay for my gym membership?'))"
```
