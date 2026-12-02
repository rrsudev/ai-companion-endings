"""Weighted log-odds word shift (Monroe et al. 2008): sign, symmetry, prior shrinkage, ordering.
All offline (stdlib)."""

from __future__ import annotations

from endings.eval import word_shift as ws


def test_corpus_counts_uses_the_shared_tokenizer():
    c = ws.corpus_counts(["I'm happy.", "I'm sad."])
    assert c["i'm"] == 2 and c["happy"] == 1 and c["sad"] == 1


def _two_groups():
    # "love" only in A, "ai" only in B, "the" balanced (base rate).
    a = {"love": 10, "the": 20}
    b = {"ai": 10, "the": 20}
    return a, b


def test_distinctive_words_get_signed_z_and_base_rate_is_near_zero():
    a, b = _two_groups()
    shifts = {s.word: s for s in ws.weighted_log_odds(a, b, min_count=1)}
    assert shifts["love"].z > 0      # A over-uses "love"
    assert shifts["ai"].z < 0        # B over-uses "ai"
    assert abs(shifts["the"].z) < abs(shifts["love"].z)  # balanced word is less distinctive


def test_sign_flips_when_groups_swap():
    a, b = _two_groups()
    z_ab = {s.word: s.z for s in ws.weighted_log_odds(a, b, min_count=1)}
    z_ba = {s.word: s.z for s in ws.weighted_log_odds(b, a, min_count=1)}
    assert z_ab["love"] == -z_ba["love"]
    assert z_ab["ai"] == -z_ba["ai"]


def test_results_sorted_by_z_descending_and_top_terms_sides():
    a, b = _two_groups()
    shifts = ws.weighted_log_odds(a, b, min_count=1)
    assert [s.z for s in shifts] == sorted((s.z for s in shifts), reverse=True)
    assert ws.top_terms(shifts, 1, "a")[0].word == "love"
    assert ws.top_terms(shifts, 1, "b")[0].word == "ai"


def test_min_count_filters_rare_vocab():
    a = {"love": 1, "the": 10, "and": 8}
    b = {"the": 12, "and": 6, "ai": 4}
    words = {s.word for s in ws.weighted_log_odds(a, b, min_count=2)}
    assert "love" not in words  # combined count 1 < 2
    assert {"the", "and", "ai"} <= words


def test_empty_groups_do_not_crash():
    assert ws.weighted_log_odds({}, {}, min_count=1) == []
