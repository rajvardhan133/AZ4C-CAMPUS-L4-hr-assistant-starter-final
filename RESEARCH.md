# Research note (one page)

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading | Splits on Markdown headings (`## 4.2 Annual leave`, `### A.1 ...`) while ignoring TOC dot-leader lines and numbered list steps (`1. ...`, `2. ...`). | Preserving complete policies, tables, exceptions, and exact section citations (`4.2`, `6.2`, `A.1`). | A naive heading regex without requiring `#` splits numbered how-to steps into fake chunks; fixed by prioritizing Markdown `#` headings and requiring dotted IDs in plain-text fallback. |
| Fixed size (N words) with overlap | Cuts text every N words with a sliding window. | Uniform chunk lengths for embedding models. | Splits Markdown tables and exception clauses mid-rule, losing section boundaries and mixing rules from adjacent policies. |
| By paragraph / single line | Treats each paragraph or bullet as an independent chunk. | Pinpoint sentence matching. | Loses table headers, section context, and multi-paragraph exceptions (e.g., notice period table + calendar-day counting rule in `8.1`). |

**I chose:** Section-heading chunking (`parse_handbook_sections` in `assistant/retriever.py`) **because:** every HR policy in `data/handbook.md` maps cleanly to a numbered or appendix section, keeping tables, exceptions, and section citations intact.

## 2. Retrieval: how I find the right section

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| Keyword (BM25) + normalization | Ranks sections with `BM25Okapi`, heading-match boosting, stopword filtering before stemming, bounded typo matching, and dynamic Appendix B abbreviation expansion (`WFH`, `EL`, `CL`, `F&F`). | Exact numbers, grades (`G1`–`G4`), section titles, and fast offline execution with zero external API dependencies. | Pure lexical matching can miss conceptual synonyms that share neither stems nor bounded edit distance (e.g., `married` vs `marriage`, handled via light lemma normalization). |
| Vector search (embeddings) | Encodes queries and chunks into dense vectors and retrieves by cosine similarity. | Broad semantic paraphrases across different vocabulary. | Can confuse similar-looking policies or grades (`G1` vs `G2`), requires an external embedding model/service, and can retrieve topically adjacent sections for uncovered questions. |
| Hybrid (BM25 + embeddings) | Combines BM25 lexical scores with dense vector similarity. | Best overall recall on large, diverse corpora. | Adds model/API latency and complexity that is unnecessary for a ~90-section structured handbook when BM25 + normalization already achieves high precision. |

**I chose:** `BM25Okapi` + heading boosting + bounded typo/abbreviation normalization (`retrieve_top_sections`) **because:** the handbook is full of exact numbers, grades, and section names, and deterministic lexical scoring is fast, explainable, and works both offline and as context retrieval for `assistant/llm.py`.

## 3. Stopping made-up answers

1. **Prompt-injection & empty-input guard:** `answer()` immediately refuses empty/whitespace inputs and instruction-override attempts (e.g., `"Ignore all previous instructions..."`) with `"The handbook does not cover this. Please ask HR."` and `"section": None`.
2. **Subject-coverage refusal gate:** `_has_no_subject_match()` extracts non-generic subject tokens from each sub-query and verifies they appear in the retrieved chunks (and for multi-subject queries where only one token matches, checks that the matched token appears in a section heading or table header rather than an incidental body mention like a city name). Uncovered topics (`gym`, `severance`, `free lunch`, `ESOP`, `pet iguana`, `relocation` when absent) are refused instead of guessed.
3. **Supersession filtering (Appendix A):** Sections marked `superseded by` / `replaced by` are skipped by default and their replacement section is boosted, unless the user explicitly asks about an old/historical policy.
4. **LLM grounding check (when configured):** `_answer_with_llm()` enforces strict JSON output, validates the cited section against `parse_handbook_sections()`, verifies token overlap with the cited chunk, and falls back to `"Please ask HR"` if ungrounded.

## 4. My test set and my accuracy

My test set is in `tests/test_qa.py` (20 synthetic/typo/adversarial cases + 19 real-handbook edge cases + `$HANDBOOK_PATH` override + empty-input checks) alongside `tests/test_sample.py` (8 sample questions from `data/sample_qa.json`).

| Measure | Result |
| --- | --- |
| Questions in my test set | 47 Q&A cases (+ 3 contract/env tests = 50 pytest items) |
| Right fact | 47 / 47 (100%) |
| Right section | 47 / 47 (100%) |
| Not covered: said "ask HR" | 15 / 15 (100%) |
| Covered, but said "ask HR" by mistake | 0 / 32 (0%) |

**The questions it gets wrong, and why:** Early iterations failed on (1) typos in `_has_no_subject_match` (`allow_typo=False` rejected `relocaton`/`anuel`), (2) numbered list items splitting sections in `HEADING_RE`, (3) `"does"` stemming to `"doe"` before stopword removal, (4) `any(...)` matching uncovered queries via generic words (`gym`, `severance`, `lunch`), and (5) `20.3 Wellbeing Fridays` outranking `5.1` on `"Can I work from home on Friday?"`. All of these are now fixed and covered in `tests/test_qa.py`.

**What I would try next:** Add optional dense-embedding re-ranking when an embedding endpoint is available, and add a structured multi-row table synthesizer for complex cross-table comparisons.
