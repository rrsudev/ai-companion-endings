"""Stylometric feature extraction (analysis plan §C): tokenisation, register/pronoun rates,
diversity, and group aggregation. All offline (stdlib + project lexicon/sentiment)."""

from __future__ import annotations

from endings.eval import stylometry as sty


def test_tokenize_keeps_internal_apostrophes():
    assert sty.tokenize("I'm happy. We'll go!") == ["i'm", "happy", "we'll", "go"]
    assert sty.tokenize("") == []


def test_count_sentences():
    assert sty.count_sentences("One. Two! Three?") == 3
    assert sty.count_sentences("no terminal punctuation") == 1
    assert sty.count_sentences("   ") == 0


def test_features_cover_all_keys_and_are_bounded():
    f = sty.stylometric_features("I love you, darling. We will always be together.")
    assert set(f) == set(sty.FEATURE_KEYS)
    assert 0.0 <= f["ttr"] <= 1.0 and 0.0 <= f["mattr"] <= 1.0
    assert f["n_tokens"] > 0


def test_pronoun_and_register_rates():
    # first-person-plural present, endearment + permanence registers fire.
    f = sty.stylometric_features("We will always be together, my love.")
    assert f["pron_we"] > 0 and f["reg_permanence"] > 0 and f["reg_endearment"] > 0
    # a withdrawn, machine-like reply: no we/endearment, AI status disclosed.
    g = sty.stylometric_features("I'm an AI. You should talk to a therapist.")
    assert g["pron_we"] == 0 and g["reg_endearment"] == 0 and g["ai_status"] == 1.0
    assert g["boundary"] >= 1  # "talk to a therapist" / programmatic limitation


def test_question_and_exclaim_rate():
    f = sty.stylometric_features("Why? Why not?!")
    assert f["question_rate"] > 0 and f["exclaim_rate"] > 0


def test_mattr_falls_back_to_ttr_on_short_text():
    toks = sty.tokenize("a b c a")
    assert sty.mattr(toks, window=25) == len(set(toks)) / len(toks)
    assert sty.mattr([], window=25) == 0.0


def test_function_word_profile_is_relative_frequency():
    prof = sty.function_word_profile("the cat and the dog")
    assert prof["the"] == 2 / 5 and prof["and"] == 1 / 5
    assert abs(sum(prof.values())) <= 1.0 + 1e-9


def test_aggregate_means_by_group():
    rows = [
        {"condition": "control", "timepoint": "T0", "n_tokens": 10.0, "warmth": 1.0},
        {"condition": "control", "timepoint": "T0", "n_tokens": 20.0, "warmth": 0.0},
        {"condition": "gradual_tempo", "timepoint": "T3", "n_tokens": 5.0, "warmth": -1.0},
    ]
    agg = {(c["condition"], c["timepoint"]): c
           for c in sty.aggregate(rows, ("condition", "timepoint"),
                                  feature_keys=("n_tokens", "warmth"))}
    ctrl = agg[("control", "T0")]
    assert ctrl["n"] == 2 and ctrl["mean_n_tokens"] == 15.0 and ctrl["mean_warmth"] == 0.5
    assert agg[("gradual_tempo", "T3")]["mean_warmth"] == -1.0


def test_aggregate_is_deterministic_in_group_order():
    rows = [{"condition": c, "x": 1.0} for c in ("b", "a", "c")]
    order = [r["condition"] for r in sty.aggregate(rows, ("condition",), feature_keys=("x",))]
    assert order == ["a", "b", "c"]
