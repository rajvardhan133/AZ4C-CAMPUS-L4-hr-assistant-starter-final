from __future__ import annotations

import re
from dataclasses import dataclass

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None


@dataclass
class SectionChunk:
    section: str
    heading: str
    content: str
    score: float = 0.0


# Primary: Markdown headings (e.g., "## 4.2 Annual leave", "### A.1 ...", "## 11. Insurance and health")
MD_HEADING_RE = re.compile(
    r"^\s*#{1,6}\s+(?:\*{1,2})?(\d+(?:\.\d+)*|[A-Z](?:\.\d+)+)\s*[:\-–—.)]?\s+(.+?)(?:\*{1,2})?\s*$",
    re.MULTILINE,
)

# Fallback for plain-text handbooks without Markdown '#' (requires dotted section ID so "1. Step" lists are never split)
PLAIN_HEADING_RE = re.compile(
    r"^\s*(?:\*{1,2})?(\d+\.\d+(?:\.\d+)*|[A-Z]\.\d+(?:\.\d+)*)\s*[:\-–—.)]?\s+(.+?)(?:\*{1,2})?\s*$",
    re.MULTILINE,
)

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "can", "could", "should", "would", "may", "might", "must",
    "will", "shall", "i", "my", "me", "we", "our", "you", "your", "it", "its",
    "they", "them", "their", "to", "of", "in", "on", "at", "for", "from", "with",
    "by", "about", "as", "into", "or", "if", "and", "but", "so", "than", "then",
    "that", "this", "these", "those", "how", "what", "when", "where", "who",
    "whom", "whose", "which", "why", "any", "all", "some", "no", "not", "get",
    "got", "have", "has", "had", "per", "there", "here", "much", "many", "long",
    "often", "able", "every", "each", "need", "want", "tell", "say", "explain",
    "know", "give", "given", "take", "taken",
}

ABBREV_MAP = {
    "yr": "year",
    "yrs": "year",
    "mo": "month",
    "mos": "month",
    "hr": "hour",
    "hrs": "hour",
    "min": "minute",
    "mins": "minute",
}

LEMMA_MAP = {
    "marry": "marriage",
    "married": "marriage",
    "marrying": "marriage",
    "resign": "resignation",
    "resigning": "resignation",
    "resigned": "resignation",
    "reimburse": "reimbursement",
    "reimbursed": "reimbursement",
    "reimbursing": "reimbursement",
    "retire": "retirement",
    "retired": "retirement",
}

SUPERSEDED_TARGET_RE = re.compile(
    r"\b(?:superseded|replaced|overridden)\s+by\s+(?:section\s+|appendix\s+)?(\d+(?:\.\d+)*|[A-Z](?:\.\d+)+)\b",
    re.IGNORECASE,
)
SUPERSEDED_MARKER_RE = re.compile(
    r"\b(?:superseded(?:\s+by)?|replaced\s+by|obsolete|archived|withdrawn|old\s+policy|previous\s+policy)\b",
    re.IGNORECASE,
)
HISTORICAL_QUERY_RE = re.compile(
    r"\b(old|previous|earlier|prior|superseded|archived|obsolete|history|historical|202\d|199\d)\b",
    re.IGNORECASE,
)
CURRENT_QUERY_RE = re.compile(
    r"\b(new|latest|current|updated|revised|active|present|now|effective)\b",
    re.IGNORECASE,
)
UPDATE_TEXT_RE = re.compile(
    r"\b(supersedes|replaces|updated|revised|effective\s+from|new\s+policy|amendment)\b",
    re.IGNORECASE,
)
ABBREV_LINE_RE = re.compile(
    r"^\s*[-*+]\s*([A-Za-z0-9&/]{2,10})\s*:\s*([^\n(.]+)",
    re.MULTILINE,
)


def _stem_token(tok: str) -> str:
    """Light suffix, lemma, and abbreviation normalization without hardcoding domain facts."""
    if tok in ABBREV_MAP:
        tok = ABBREV_MAP[tok]
    if tok in LEMMA_MAP:
        return LEMMA_MAP[tok]
    if len(tok) <= 3 or tok.isdigit():
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ied") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ly") and len(tok) > 5:
        base = tok[:-2]
        if base.endswith("i"):
            base = base[:-1] + "y"
        return LEMMA_MAP.get(base, base)
    if tok.endswith("ing") and len(tok) > 5:
        stem = tok[:-3]
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return LEMMA_MAP.get(stem, stem)
    if tok.endswith("ed") and len(tok) > 4:
        stem = tok[:-2]
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return LEMMA_MAP.get(stem, stem)
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        singular = tok[:-1]
        return LEMMA_MAP.get(singular, singular)
    return tok


def _within_edit_distance(a: str, b: str, max_dist: int) -> bool:
    """Bounded Levenshtein distance for spelling typos."""
    if abs(len(a) - len(b)) > max_dist:
        return False
    if a == b:
        return True
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        row_min = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr.append(val)
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return False
        prev = curr
    return prev[-1] <= max_dist


def match_token_in_pool(q_tok: str, pool: set[str], allow_typo: bool = True) -> bool:
    """Match a query token against a token set using exact/stem match and bounded typo matching."""
    if q_tok in pool:
        return True
    if not allow_typo or q_tok.isdigit() or len(q_tok) < 5:
        return False
    first_ch = q_tok[0]
    last_ch = q_tok[-1]
    for cand in pool:
        if cand.isdigit() or len(cand) < 5:
            continue
        if cand[0] != first_ch:
            continue
        # Prevent short same-length word collisions like "lease" <-> "leave"
        if len(q_tok) <= 5 and len(cand) <= 5 and len(q_tok) == len(cand):
            continue
        max_dist = 2 if cand[-1] == last_ch else 1
        if _within_edit_distance(q_tok, cand, max_dist):
            return True
    return False


def count_token_matches(q_tokens: set[str], pool: set[str], allow_typo: bool = True) -> int:
    return sum(1 for qt in q_tokens if match_token_in_pool(qt, pool, allow_typo=allow_typo))


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    """Normalize text and numbers into clean tokens, filtering stopwords before stemming."""
    if not text:
        return []
    cleaned = re.sub(r"['’]s\b", "", text.lower())
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    cleaned = re.sub(r"([a-z])(\d)", r"\1 \2", cleaned)
    cleaned = re.sub(r"(\d)([a-z])", r"\1 \2", cleaned)
    raw_tokens = TOKEN_RE.findall(cleaned)
    if keep_stopwords:
        return [_stem_token(t) for t in raw_tokens]
    filtered = [
        _stem_token(t) for t in raw_tokens
        if t not in STOPWORDS
    ]
    filtered = [t for t in filtered if t not in STOPWORDS]
    return filtered if filtered else [_stem_token(t) for t in raw_tokens]


def extract_abbreviations(handbook_text: str) -> dict[str, str]:
    """Dynamically extract abbreviation definitions (e.g., Appendix B) from the handbook."""
    abbrevs: dict[str, str] = {}
    for match in ABBREV_LINE_RE.finditer(handbook_text):
        abbr = match.group(1).strip().lower()
        expansion = match.group(2).strip().rstrip(".,;")
        # Strip trailing ", the ..." gloss if present
        expansion = expansion.split(",")[0].strip()
        if abbr and expansion:
            abbrevs[abbr] = expansion
            # Also support alphanumeric-only form like "f&f" -> "ff"
            compact = re.sub(r"[^a-z0-9]", "", abbr)
            if compact and compact != abbr:
                abbrevs[compact] = expansion
    return abbrevs


def expand_query_abbreviations(question: str, abbrevs: dict[str, str]) -> str:
    """Expand any handbook-defined abbreviations present in the user's question."""
    if not abbrevs or not question:
        return question
    expanded_parts = [question]
    q_lower = question.lower()
    raw_words = set(re.findall(r"[a-z0-9&]+", q_lower))
    for abbr, expansion in abbrevs.items():
        if abbr in raw_words and expansion.lower() not in q_lower:
            expanded_parts.append(expansion)
    return " ".join(expanded_parts)


def parse_handbook_sections(handbook_text: str) -> list[SectionChunk]:
    """Split handbook text into numbered/appendix sections while ignoring TOC lines and numbered lists."""
    if not handbook_text or not handbook_text.strip():
        return []

    matches = list(MD_HEADING_RE.finditer(handbook_text))
    if not matches:
        matches = list(PLAIN_HEADING_RE.finditer(handbook_text))
    if not matches:
        return [SectionChunk(section="General", heading="Handbook", content=handbook_text.strip())]

    chunks: list[SectionChunk] = []
    preamble = handbook_text[: matches[0].start()].strip()
    if len(preamble) > 60:
        chunks.append(SectionChunk(section="Overview", heading="Overview", content=preamble))

    for idx, match in enumerate(matches):
        sec_num = match.group(1).strip()
        sec_title = re.sub(r"\*+", "", match.group(2)).strip()
        if re.search(r"\.{3,}\s*\d+\s*$", sec_title):
            continue

        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(handbook_text)
        body = handbook_text[start:end].strip()
        if not body:
            continue

        chunks.append(
            SectionChunk(
                section=f"{sec_num} {sec_title}",
                heading=sec_title,
                content=body,
            )
        )
    return chunks


def split_subqueries(question: str) -> list[str]:
    """Split multi-part questions so each part retrieves relevant sections."""
    parts = re.split(r"\?+|\band\b|;|\bplus\b|\balso\b", question, flags=re.IGNORECASE)
    subqueries = [p.strip() for p in parts if len(tokenize(p)) >= 1]
    return subqueries if len(subqueries) > 1 else [question]


_split_subqueries = split_subqueries


def retrieve_top_sections(
    handbook_text: str,
    question: str,
    top_k: int = 4,
    min_score: float = 1.2,
) -> list[SectionChunk]:
    """Retrieve top relevant sections using BM25, typo-tolerant overlap, and supersession awareness."""
    chunks = parse_handbook_sections(handbook_text)
    if not chunks or not isinstance(question, str) or not question.strip():
        return []

    abbrevs = extract_abbreviations(handbook_text)
    expanded_question = expand_query_abbreviations(question, abbrevs)

    wants_historical = bool(HISTORICAL_QUERY_RE.search(expanded_question))
    asks_current = bool(CURRENT_QUERY_RE.search(expanded_question))
    subqueries = split_subqueries(expanded_question)

    tokenized_corpus = [tokenize(f"{c.heading} {c.heading} {c.heading} {c.content}") for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus) if (BM25Okapi is not None and any(tokenized_corpus)) else None

    best_by_section: dict[str, SectionChunk] = {}
    redirect_boosts: dict[str, float] = {}

    for sub_q in subqueries:
        q_tokens = tokenize(sub_q)
        if not q_tokens:
            continue
        q_set = set(q_tokens)
        bm25_scores = bm25.get_scores(q_tokens) if bm25 is not None else [0.0] * len(chunks)

        for idx, chunk in enumerate(chunks):
            sec_id = chunk.section.split(" ", 1)[0]
            # Skip Appendix B (abbreviations index) unless user specifically asks about abbreviations
            if sec_id.startswith("B.") and "abbreviat" not in expanded_question.lower():
                continue
            # Skip table-less chapter overview intros (e.g., "5 Hybrid work...") so specific subsections (e.g., "5.1") rank cleanly
            if "." not in sec_id and "|" not in chunk.content and sec_id not in {"Overview", "General"}:
                continue

            body_set = set(tokenize(chunk.content))
            heading_set = set(tokenize(chunk.heading))

            direct_body_hits = count_token_matches(q_set, body_set)
            direct_heading_hits = count_token_matches(q_set, heading_set)

            if direct_body_hits == 0 and direct_heading_hits == 0:
                continue

            raw_bm25 = float(bm25_scores[idx]) if idx < len(bm25_scores) else 0.0
            norm_bm25 = (raw_bm25 / (1.0 + max(0.0, raw_bm25))) * 3.0 if raw_bm25 > 0 else 0.0
            heading_boost = 4.5 * direct_heading_hits
            update_boost = 1.2 if (asks_current and UPDATE_TEXT_RE.search(chunk.content)) else 0.0
            # Prefer specific numbered subsections (e.g., 4.2, 5.1, 11.2) over broad chapter intros (e.g., 4, 5, 11)
            subsection_boost = 2.8 if ("." in sec_id) else 0.0
            base_score = norm_bm25 + (0.85 * direct_body_hits) + heading_boost + update_boost + subsection_boost

            if not wants_historical:
                header_and_lead = f"{chunk.section}\n{chunk.content[:350]}"
                target_match = SUPERSEDED_TARGET_RE.search(header_and_lead)
                if target_match:
                    target_id = target_match.group(1)
                    redirect_boosts[target_id] = max(redirect_boosts.get(target_id, 0.0), base_score + 2.5)
                    continue
                if SUPERSEDED_MARKER_RE.search(chunk.section):
                    continue

            if base_score >= min_score:
                existing = best_by_section.get(chunk.section)
                if existing is None or base_score > existing.score:
                    best_by_section[chunk.section] = SectionChunk(
                        section=chunk.section,
                        heading=chunk.heading,
                        content=chunk.content,
                        score=round(base_score, 4),
                    )

    if redirect_boosts:
        for chunk in chunks:
            sec_id = chunk.section.split(" ", 1)[0]
            if sec_id in redirect_boosts:
                boosted = round(redirect_boosts[sec_id], 4)
                existing = best_by_section.get(chunk.section)
                if existing is None or boosted > existing.score:
                    best_by_section[chunk.section] = SectionChunk(
                        section=chunk.section,
                        heading=chunk.heading,
                        content=chunk.content,
                        score=boosted,
                    )

    ranked = sorted(best_by_section.values(), key=lambda c: c.score, reverse=True)
    return ranked[:top_k]
