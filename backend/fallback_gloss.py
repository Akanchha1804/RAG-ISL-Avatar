"""Clause-aware rule glossing for the word-by-word fallback.

The fine-tuned Flan-T5 checkpoint is intentionally small and its output is
rejected when it invents tokens or drops source content.  The fallback still
needs to produce useful ISL order for a multi-clause sentence instead of
running one SOV reorder across every clause.  This module keeps the existing
``isl_grammar.canonicalize`` rules as the single source of truth for tokens
and adds only clause boundaries and three compositional ISL patterns:

* presentational ``it is a <head> of <modifier>`` -> ``THAT <modifier> <head>``
  (the English copula/article are not signed; THAT is the existing CISLR sign)
* a trailing speaker comment such as ``I must add`` is discourse filler and
  not part of the signed proposition
* intensifiers before an adjective that has no recorded sign (so it must be
  fingerspelled, e.g. ``VERY INTERESTING``) stay in the gloss.  Existing
  recorded adjectives keep the old amplifier-drop behaviour.

No sign is invented here: tokens either resolve to recorded gloss clips or to
the reviewed A-Z fingerspelling path in ``main.attach_baked_animation``.
"""

from __future__ import annotations

import re
from typing import List

from isl_grammar import (
    ARTICLES,
    BE_VERBS,
    CONTRACTION_MAP,
    CORE_VERBS,
    HAVE_MAP,
    IRREGULAR_VERBS,
    MODALS,
    AUX_DO,
    canonicalize,
)

_CLAUSE_SPLIT = re.compile(r"([,.;:!?]+)")
_SENTENCE_PUNCT = ".;:!?"
_AMPLIFIERS = ("VERY", "REALLY", "EXTREMELY")
_SPEAKER_ACTIONS = (
    r"(?:ADD|SAY|MENTION|NOTE|ADMIT|CONFESS|OBSERVE|REMARK|"
    r"STRESS|EMPHASIZE|EMPHASISE|REMIND|REPEAT|POINT\s+OUT|"
    r"TELL\s+YOU)"
)
_SPEAKER_TAG = re.compile(
    r"^(?:I|WE)\s+(?:"
    r"(?:MUST|SHOULD|CAN|COULD|MAY|MIGHT|WOULD|WILL)\s+"
    r"(?:(?:ALSO|JUST)\s+)*(?:LIKE\s+TO\s+)?"
    r"|(?:HAVE|NEED|HAD|WANT)\s+TO\s+(?:(?:ALSO|JUST)\s+)*"
    r")" + _SPEAKER_ACTIONS + r"$"
)
_COORDINATION = re.compile(r"\s+((?:AND|BUT|SO|BECAUSE|THEN))\s+", re.IGNORECASE)
_PRESENTATIONAL_START = re.compile(
    r"\b(?:IT|THIS|THAT)(?:'S|\s+(?:IS|ARE))\b", re.IGNORECASE
)
_AMP_MARK = "__AMP_{}__"
_ING_MARK = "__ING_{}__"
_SUBJECTS = {"I", "YOU", "HE", "SHE", "IT", "WE", "THEY", "THIS", "THAT", "THERE"}
_FINITE = BE_VERBS | MODALS | AUX_DO | CORE_VERBS | set(HAVE_MAP) | {"HAS", "HAD"}
_TYPOGRAPHIC_QUOTES = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
})
_EXTRA_CONTRACTIONS = {
    "THAT'S": ("THAT", "IS"),
    "THERE'S": ("THERE", "IS"),
    "HERE'S": ("HERE", "IS"),
    "WHAT'S": ("WHAT", "IS"),
    "WHERE'S": ("WHERE", "IS"),
    "WHO'S": ("WHO", "IS"),
}


def _normalise_punctuation(text: str) -> str:
    return str(text or "").translate(_TYPOGRAPHIC_QUOTES)


def _clean_tokens(text: str) -> List[str]:
    return [
        token.strip(".,!?;:'\"()[]{}").upper()
        for token in _normalise_punctuation(text).split()
        if token.strip(".,!?;:'\"()[]{}")
    ]


def _expand_contractions(tokens: List[str]) -> List[str]:
    expanded: List[str] = []
    for token in tokens:
        expanded.extend(
            CONTRACTION_MAP.get(
                token, _EXTRA_CONTRACTIONS.get(token, (token,))
            )
        )
    return expanded


def _clause_tokens(text: str) -> List[str]:
    return _expand_contractions(_clean_tokens(text))


def _looks_like_predicate_word(token: str) -> bool:
    """Verb-ish cue used only after an explicit subject token."""
    if token in _FINITE or token in IRREGULAR_VERBS:
        return True
    if len(token) > 4 and (token.endswith("ING") or token.endswith("ED")):
        return True
    if len(token) > 3 and token.endswith("S") and not token.endswith("SS"):
        if token.endswith("IES") and (token[:-3] + "Y") in CORE_VERBS:
            return True
        if token[:-1] in CORE_VERBS or token[:-2] in CORE_VERBS:
            return True
    return False


def _looks_like_clause(text: str) -> bool:
    """Cue for comma boundaries; lists and gerund phrases stay one clause."""
    tokens = _clause_tokens(text)
    if not tokens:
        return False
    if _looks_like_explicit_clause(text):
        return True
    return any(
        token in _FINITE or token in IRREGULAR_VERBS for token in tokens
    )


def _looks_like_explicit_clause(text: str) -> bool:
    """True when a coordination's right side has its own subject + predicate."""
    tokens = _clause_tokens(text)
    for index, token in enumerate(tokens[:6]):
        if token not in _SUBJECTS:
            continue
        for nxt in tokens[index + 1:index + 4]:
            if _looks_like_predicate_word(nxt):
                return True
    return False


def _split_coordinated(text: str) -> List[str]:
    for match in reversed(list(_COORDINATION.finditer(text))):
        left = text[:match.start()].strip()
        right = text[match.start():].strip()
        if not left or not right:
            continue
        if _looks_like_explicit_clause(right):
            return _split_coordinated(left) + _split_coordinated(right)
    return [text]


def _split_presentational(text: str) -> List[str]:
    for match in reversed(list(_PRESENTATIONAL_START.finditer(text))):
        left = text[:match.start()].strip()
        right = text[match.start():].strip()
        if not left or not right:
            continue
        tokens = _drop_trailing_speaker_tag(_clause_tokens(right))
        if _presentational_gloss(tokens) is not None:
            return _split_presentational(left) + _split_presentational(right)
    return [text]


def split_clauses(text: str) -> List[str]:
    """Split a sentence at real clause boundaries.

    Periods/exclamations/questions always split.  A comma only splits when the
    following piece reads as a clause, so comma lists ("apples, oranges and
    bananas") stay one clause and keep their canonical token order.  The same
    conservative boundary tests also split unpunctuated coordinated clauses
    and clauses that start a presentational "it is a ... of ..." pattern.
    """
    parts = _CLAUSE_SPLIT.split(_normalise_punctuation(text))
    clauses: List[str] = []
    current = ""
    for index in range(0, len(parts), 2):
        piece = parts[index].strip()
        delimiter = parts[index + 1] if index + 1 < len(parts) else ""
        next_piece = parts[index + 2].strip() if index + 2 < len(parts) else ""
        if piece:
            current = f"{current} {piece}".strip()
        if not delimiter:
            continue
        hard = any(ch in _SENTENCE_PUNCT for ch in delimiter)
        # A comma before a pure speaker tag ("..., I must add") keeps the
        # tag attached to the clause so the trailing-tag rule can see the
        # full "..., and very interesting, I must add" shape.
        if not hard and _is_speaker_tag(_clause_tokens(next_piece)):
            continue
        if hard or _looks_like_clause(next_piece):
            if current:
                clauses.append(current)
            current = ""
    if current:
        clauses.append(current)

    staged: List[str] = []
    for clause in clauses:
        for coordinated in _split_coordinated(clause):
            staged.extend(_split_presentational(coordinated))
    return staged


def _is_speaker_tag(tokens: List[str]) -> bool:
    if tokens and tokens[0] in ("AND", "BUT", "SO"):
        tokens = tokens[1:]
    return bool(tokens) and bool(_SPEAKER_TAG.match(" ".join(tokens)))


def _drop_trailing_speaker_tag(tokens: List[str]) -> List[str]:
    for start in range(1, len(tokens)):
        if _is_speaker_tag(tokens[start:]):
            return tokens[:start]
    return tokens


def _canonicalize_with_amplifiers(tokens: List[str]) -> List[str]:
    """Canonicalize tokens while retaining select amplifiers.

    Amplifiers are temporarily represented as opaque tokens so the shared
    canonicalizer does not drop them before ``main._normalise_gloss`` can
    keep them next to a fingerspelled adjective.  An ``-ing`` word directly
    after an amplifier is protected too, so the stemmer does not replace e.g.
    INTERESTING with the different recorded sign INTEREST.
    """
    protected: List[str] = []
    marks: dict[str, str] = {}
    for index, token in enumerate(tokens):
        if token in _AMPLIFIERS:
            mark = _AMP_MARK.format(token)
            protected.append(mark)
            marks[mark] = token
        elif (
            index > 0
            and tokens[index - 1] in _AMPLIFIERS
            and len(token) > 4
            and token.endswith("ING")
        ):
            mark = _ING_MARK.format(index)
            protected.append(mark)
            marks[mark] = token
        else:
            protected.append(token)
    canonical, _dropped = canonicalize(protected)
    return [marks.get(token, token) for token in canonical]


def _canonical_clause(tokens: List[str]) -> List[str]:
    return _canonicalize_with_amplifiers(tokens)


def _presentational_gloss(tokens: List[str]) -> List[str] | None:
    """``it is a <head> of <modifier>`` -> ``THAT <modifier> <head>``."""
    prefix: List[str] = []
    if tokens and tokens[0] in ("AND", "BUT", "SO"):
        prefix, _ = canonicalize([tokens[0]])
        tokens = tokens[1:]
    if len(tokens) < 5 or tokens[0] not in ("IT", "THIS", "THAT"):
        return None
    if tokens[1] not in ("IS", "ARE") or tokens[2] not in ARTICLES:
        return None
    rest = [token for token in tokens[3:] if token not in ARTICLES]
    if "OF" not in rest:
        return None
    of_index = rest.index("OF")
    head = rest[:of_index]
    modifier = rest[of_index + 1:]
    if not head or not modifier:
        return None
    head_canon = _canonicalize_with_amplifiers(head)
    modifier_canon = _canonicalize_with_amplifiers(modifier)
    if not head_canon or not modifier_canon:
        return None
    return [*prefix, "THAT", *modifier_canon, *head_canon]


def gloss_clause(text: str) -> List[str]:
    tokens = _clause_tokens(text)
    tokens = _drop_trailing_speaker_tag(tokens)
    if not tokens:
        return []
    presentational = _presentational_gloss(tokens)
    if presentational is not None:
        return presentational
    return _canonical_clause(tokens)


def fallback_gloss_sequence(text: str) -> List[str]:
    """Return the rule-based ISL gloss sequence for the fallback path."""
    clauses = split_clauses(text)
    # "..., and very interesting, I must add": comma-splitting can leave the
    # discourse comment as its own final clause.  Drop it only when another
    # clause precedes it, so a stand-alone "I must add" is not erased.
    while len(clauses) > 1 and _is_speaker_tag(_clause_tokens(clauses[-1])):
        clauses.pop()
    sequence: List[str] = []
    for clause in clauses:
        sequence.extend(gloss_clause(clause))
    return sequence


def fallback_gloss(text: str) -> str:
    return " ".join(fallback_gloss_sequence(text))
