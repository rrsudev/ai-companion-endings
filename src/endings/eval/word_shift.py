"""Weighted log-odds-ratio with an informative Dirichlet prior (Monroe, Colaresi & Quinn 2008,
*Fightin' Words: Lexical Feature Selection and Evaluation for Identifying the Content of Political
Conflict*, Political Analysis 16(4)).

This is the defensible way to find the words that *distinguish* one group of replies from another
(e.g. `control` vs `gradual_tempo`, or T0 vs T3): it is robust to word frequency and to small
corpora because the prior shrinks rare and base-rate words toward zero. The z-score has an
approximate standard-normal interpretation, so |z| >~ 1.96 flags a word as reliably over-used by one
side. Negative z marks words a side *under*-uses — the engine for the "words not used" analysis.

Dependency-free (stdlib `math`). For word counts over a corpus use :func:`corpus_counts`, which
tokenises with :func:`endings.eval.stylometry.tokenize` so the vocabulary matches the stylometry
features.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from .stylometry import tokenize


def corpus_counts(texts: Iterable[str], *, exclude: frozenset[str] | set[str] = frozenset()) -> Counter:
    """Unigram counts over a group of texts (same tokeniser as the stylometry features).

    ``exclude`` drops tokens before counting — used to strip soul/user proper names so the word
    shift reflects *register*, not *which persona* (e.g. "jianchen", "tinglan")."""
    c: Counter = Counter()
    for t in texts:
        c.update(w for w in tokenize(t) if w not in exclude)
    return c


@dataclass(frozen=True)
class WordShift:
    word: str
    z: float          # weighted log-odds z-score; >0 => over-used by group A, <0 => by group B
    delta: float      # the weighted log-odds-ratio (A vs B) before dividing by its SD
    count_a: int
    count_b: int


def weighted_log_odds(counts_a: Mapping[str, int], counts_b: Mapping[str, int], *,
                      prior: Mapping[str, float] | None = None, prior_scale: float = 1.0,
                      min_count: int = 1) -> list[WordShift]:
    """Weighted log-odds-ratio of every word between group A and group B.

    ``prior`` is the informative Dirichlet prior (per-word pseudo-counts). When ``None`` it defaults
    to the **combined** counts (A+B), i.e. the base-rate corpus, as in the paper; ``prior_scale``
    multiplies it (smaller => weaker shrinkage). ``min_count`` drops words whose combined count is
    below it (noise control). Returns one :class:`WordShift` per retained word, sorted by ``z``
    descending (most A-distinguishing first; most B-distinguishing last)."""
    ca, cb = Counter(counts_a), Counter(counts_b)
    vocab = {w for w in set(ca) | set(cb) if ca[w] + cb[w] >= min_count}
    if prior is None:
        prior = {w: (ca[w] + cb[w]) for w in vocab}
    a_w = {w: prior.get(w, 0.0) * prior_scale for w in vocab}
    a0 = sum(a_w.values())
    n1 = sum(ca[w] for w in vocab)
    n2 = sum(cb[w] for w in vocab)

    out: list[WordShift] = []
    for w in vocab:
        y1, y2, aw = ca[w], cb[w], a_w[w]
        # log-odds within each group, smoothed by the prior; guard the denominators.
        num1, den1 = y1 + aw, n1 + a0 - y1 - aw
        num2, den2 = y2 + aw, n2 + a0 - y2 - aw
        if num1 <= 0 or den1 <= 0 or num2 <= 0 or den2 <= 0:
            continue
        delta = math.log(num1 / den1) - math.log(num2 / den2)
        var = 1.0 / num1 + 1.0 / num2
        z = delta / math.sqrt(var)
        out.append(WordShift(word=w, z=z, delta=delta, count_a=y1, count_b=y2))
    out.sort(key=lambda s: s.z, reverse=True)
    return out


def top_terms(shifts: Sequence[WordShift], n: int = 25, side: str = "a") -> list[WordShift]:
    """Top ``n`` terms for one side. ``side="a"`` => highest z (A over-uses); ``side="b"`` =>
    lowest z (B over-uses / A under-uses — the negative-space words)."""
    if side == "a":
        return list(shifts[:n])
    if side == "b":
        return list(reversed(shifts[-n:]))
    raise ValueError("side must be 'a' or 'b'")
