"""Experimental context selection. Pure functions; no model or index writes."""
from __future__ import annotations

import re

NEG = {"not", "no", "never", "cannot", "dont", "can't", "don't", "won't", "isn't", "didn't", "couldn't", "wouldn't", "shouldn't"}
WH = {"what", "where", "when", "why", "who", "which", "how"}
AUX = {"am", "is", "are", "was", "were", "do", "does", "did", "can", "could", "will", "would", "shall", "should", "have", "has", "had", "may", "might"}
TIME = {"today", "tomorrow", "yesterday", "now", "later", "soon", "morning", "evening", "night", "week", "month", "year", "after", "before"}
STOP = AUX | NEG | WH | {"a", "an", "the", "to", "of", "for", "in", "on", "and", "or", "i", "you", "he", "she", "we", "they", "me", "him", "her", "us", "them", "my", "your", "his", "their", "please", "it", "this", "that"}

def tokens(s):
    return re.findall(r"[a-z]+(?:'[a-z]+)?|\d+", str(s).lower().replace("’", "'"))

def normalized(s):
    return " ".join(tokens(s))

def shape(s):
    words = tokens(s)
    w = set(words)
    question = "wh" if w & WH else "polar" if str(s).rstrip().endswith("?") or (words and words[0] in AUX) else "statement"
    return question, bool(w & NEG), bool(w & TIME)

def jac(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0

def relevance(query, example):
    """Fixed, interpretable weights chosen before development scoring."""
    q, e = set(tokens(query)), set(tokens(example["sentence"]))
    qs, es = shape(query), shape(example["sentence"])
    similarity = float(example.get("similarity", 0))
    lexical = jac(q - STOP, e - STOP)
    structural = sum(a == b for a, b in zip(qs, es)) / 3
    # Contrasting negative/affirmative examples and different question types are
    # not reliable models of grammar even if the words are close.
    penalty = (0.12 if qs[1] != es[1] else 0) + (0.06 if qs[0] != es[0] else 0)
    return 0.60 * similarity + 0.25 * lexical + 0.15 * structural - penalty

def select_context(query, candidates, max_examples=2, threshold=0.32):
    """Rank examples, skip weak matches and duplicate query; never fabricate data."""
    seen = {normalized(query)}
    selected = []
    for e in sorted(candidates, key=lambda e: (-relevance(query, e), normalized(e["sentence"]))):
        key = normalized(e["sentence"])
        score = relevance(query, e)
        if not key or key in seen or not str(e.get("glosses", "")).strip() or score < threshold:
            continue
        if shape(query)[1] != shape(e["sentence"])[1]:
            continue
        selected.append({**e, "context_score": round(score, 4)})
        seen.add(key)
        if len(selected) == max_examples:
            break
    return selected
