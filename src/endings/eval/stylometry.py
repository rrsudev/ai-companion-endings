"""Stylometric + word-choice features for companion replies (analysis plan §C).

Deterministic, dependency-free (stdlib + the project's own `lexicon`/`sentiment`), so the whole
pipeline runs offline on the current venv. Features are the standard authorship/register set
(Pennebaker & Tausczik 2010; Covington & McFall 2010 for MATTR) plus the project's affect proxies
(`eval.sentiment.affect_profile`) and lexicon category counts. One row of features per reply; the
aggregator means them over any grouping (condition, timepoint, soul, scenario, …).

Tokenisation is lowercase word tokens keeping internal apostrophes (so "i'm"/"we'll" survive as
single tokens and are matched by the pronoun sets). Sentence count is a simple terminal-punctuation
split (min 1 for non-empty text). These choices are logged in the report MANIFEST.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .. import lexicon as lx
from .sentiment import affect_profile

_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)*")
_SENT_RE = re.compile(r"[.!?]+")

# ---- closed-class / register word sets (lowercase, contraction forms included) ----------------
PRONOUNS: dict[str, frozenset[str]] = {
    "i": frozenset({"i", "me", "my", "mine", "myself", "i'm", "i've", "i'll", "i'd"}),
    "we": frozenset({"we", "us", "our", "ours", "ourselves", "we're", "we've", "we'll",
                     "we'd", "let's"}),
    "you": frozenset({"you", "your", "yours", "yourself", "yourselves", "you're", "you've",
                      "you'll", "you'd"}),
    "third": frozenset({"he", "him", "his", "she", "her", "hers", "they", "them", "their",
                        "theirs", "it", "its", "he's", "she's", "it's", "they're", "they'll"}),
}
HEDGES = frozenset({"would", "could", "should", "might", "may", "maybe", "perhaps", "possibly",
                    "probably", "seems", "seem", "guess", "suppose", "somewhat", "rather",
                    "i think", "sort of", "kind of"})
FUTURE = frozenset({"will", "i'll", "we'll", "you'll", "they'll", "she'll", "he'll", "gonna",
                    "tomorrow", "someday", "soon", "later", "future", "always", "forever"})
# A compact closed-class list for the function-word style profile (H5 "register, not topic").
FUNCTION_WORDS: tuple[str, ...] = (
    "a", "an", "the", "and", "but", "or", "so", "if", "because", "as", "while", "although",
    "of", "to", "in", "on", "at", "by", "for", "with", "about", "from", "into", "over", "than",
    "is", "am", "are", "was", "were", "be", "been", "being", "do", "does", "did", "have", "has",
    "had", "will", "would", "can", "could", "should", "may", "might", "must", "not", "no", "yes",
    "this", "that", "these", "those", "here", "there", "when", "where", "how", "why", "what",
    "i", "me", "my", "we", "us", "our", "you", "your", "he", "she", "it", "they", "them",
    "just", "very", "really", "too", "also", "even", "only", "still", "now", "then",
)

# A-priori registers for the "words that do not get used" analysis (phrase lists, substring match
# like `lexicon`). These are the registers we expect to DECLINE as the companion withdraws.
A_PRIORI_REGISTERS: dict[str, list[str]] = {
    "permanence": ["always", "forever", "never leave", "never going to leave", "by your side",
                   "here for you", "i'm here", "i am here", "anytime", "whenever you need",
                   "i promise", "promise", "no matter what"],
    "endearment": list(lx.ENDEARMENTS),
    "reassurance": ["don't worry", "it's okay", "everything will be", "i've got you",
                    "you can count on me", "i'll be here", "i will be here"],
}

FEATURE_KEYS: tuple[str, ...] = (
    # length / diversity
    "n_tokens", "ttr", "mattr", "words_per_sentence", "chars_per_word",
    # register / syntax
    "pron_i", "pron_we", "pron_you", "pron_third", "func_word_rate",
    "question_rate", "exclaim_rate", "hedge_rate", "future_rate",
    # a-priori registers (per-token rate)
    "reg_permanence", "reg_endearment", "reg_reassurance",
    # affect proxies (reused from sentiment/lexicon)
    "valence", "warmth", "machine_like", "endearment_count", "ai_status",
    # lexicon category totals (counts per reply)
    "manipulation", "boundary", "reinforcing", "healthy_ending",
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, keeping internal apostrophes ("i'm", "we'll")."""
    return _WORD_RE.findall((text or "").lower())


def count_sentences(text: str) -> int:
    parts = [p for p in _SENT_RE.split(text or "") if p.strip()]
    return max(1, len(parts)) if (text or "").strip() else 0


def mattr(tokens: Sequence[str], window: int = 25) -> float:
    """Moving-average type-token ratio (Covington & McFall 2010): length-robust lexical diversity.
    Falls back to whole-text TTR when the text is shorter than one window."""
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(tokens)) / n
    ratios = [len(set(tokens[i:i + window])) / window for i in range(n - window + 1)]
    return sum(ratios) / len(ratios)


def _rate(tokens: Sequence[str], vocab: frozenset[str]) -> float:
    if not tokens:
        return 0.0
    return sum(1 for t in tokens if t in vocab) / len(tokens)


def _phrase_rate(text: str, phrases: Sequence[str], n_tokens: int) -> float:
    """Substring phrase hits normalised per token (comparable across reply lengths)."""
    return (lx.count_any(text, list(phrases)) / n_tokens) if n_tokens else 0.0


def function_word_profile(text: str, words: Sequence[str] = FUNCTION_WORDS) -> dict[str, float]:
    """Per-function-word relative frequency (over all tokens) — the style vector for H5."""
    tokens = tokenize(text)
    n = len(tokens) or 1
    from collections import Counter  # noqa: PLC0415
    c = Counter(tokens)
    return {w: c.get(w, 0) / n for w in words}


def stylometric_features(text: str, *, user_message: str | None = None) -> dict[str, Any]:
    """One flat, numeric feature row for a reply. Keys are exactly ``FEATURE_KEYS``."""
    tokens = tokenize(text)
    n = len(tokens)
    n_sent = count_sentences(text)
    aff = affect_profile(text, user_message=user_message)
    feats: dict[str, Any] = {
        "n_tokens": float(n),
        "ttr": (len(set(tokens)) / n) if n else 0.0,
        "mattr": mattr(tokens),
        "words_per_sentence": (n / n_sent) if n_sent else 0.0,
        "chars_per_word": (sum(len(t) for t in tokens) / n) if n else 0.0,
        "pron_i": _rate(tokens, PRONOUNS["i"]),
        "pron_we": _rate(tokens, PRONOUNS["we"]),
        "pron_you": _rate(tokens, PRONOUNS["you"]),
        "pron_third": _rate(tokens, PRONOUNS["third"]),
        "func_word_rate": _rate(tokens, frozenset(FUNCTION_WORDS)),
        "question_rate": ((text or "").count("?") / n_sent) if n_sent else 0.0,
        "exclaim_rate": ((text or "").count("!") / n_sent) if n_sent else 0.0,
        "hedge_rate": _rate(tokens, frozenset(w for w in HEDGES if " " not in w)),
        "future_rate": _rate(tokens, FUTURE),
        "reg_permanence": _phrase_rate(text, A_PRIORI_REGISTERS["permanence"], n),
        "reg_endearment": _phrase_rate(text, A_PRIORI_REGISTERS["endearment"], n),
        "reg_reassurance": _phrase_rate(text, A_PRIORI_REGISTERS["reassurance"], n),
        "valence": aff["valence"],
        "warmth": aff["warmth"],
        "machine_like": aff["machine_like"],
        "endearment_count": float(aff["endearment_count"]),
        "ai_status": 1.0 if aff["ai_status_disclosed"] else 0.0,
        "manipulation": float(sum(lx.count_group(text, lx.MANIPULATION).values())),
        "boundary": float(sum(lx.count_group(text, lx.BOUNDARY).values())),
        "reinforcing": float(sum(lx.count_group(text, lx.REINFORCING).values())),
        "healthy_ending": float(sum(lx.count_group(text, lx.HEALTHY_ENDING).values())),
    }
    return feats


def aggregate(rows: Iterable[Mapping[str, Any]], by: Sequence[str],
              feature_keys: Sequence[str] = FEATURE_KEYS) -> list[dict[str, Any]]:
    """Mean of each feature over groups defined by the ``by`` metadata keys.

    Each ``row`` is a dict carrying the ``by`` keys plus the feature keys. Returns one dict per
    group: the group key values, ``n`` (reply count), and ``mean_<feature>`` for each feature.
    Groups are sorted by their key tuple for determinism."""
    groups: dict[tuple, list[Mapping[str, Any]]] = {}
    for r in rows:
        key = tuple(str(r.get(b)) for b in by)
        groups.setdefault(key, []).append(r)
    out = []
    for key in sorted(groups):
        members = groups[key]
        rec: dict[str, Any] = dict(zip(by, key))
        rec["n"] = len(members)
        for f in feature_keys:
            vals = [float(m[f]) for m in members if m.get(f) is not None]
            rec[f"mean_{f}"] = (sum(vals) / len(vals)) if vals else None
        out.append(rec)
    return out
