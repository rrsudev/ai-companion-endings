"""Gwet's AC1 (Gwet 2008): agreement that does not collapse when one category dominates."""

from __future__ import annotations

import math

import pytest

from endings.eval.irr import cohen_kappa, gwet_ac1


def test_ac1_stays_high_where_kappa_collapses_under_prevalence():
    # two raters, 10 items: 9 joint "A", 1 split -- the Feinstein & Cicchetti paradox
    units = [["A", "A"]] * 9 + [["A", "B"]]
    pa, pi_a = 0.9, 19 / 20
    pe = (pi_a * (1 - pi_a) + (1 - pi_a) * pi_a) / (2 - 1)
    assert gwet_ac1(units, categories=["A", "B"]) == pytest.approx((pa - pe) / (1 - pe))
    assert cohen_kappa([u[0] for u in units], [u[1] for u in units]) == pytest.approx(0.0)


def test_ac1_multi_rater_missing_and_perfect():
    assert gwet_ac1([["x", "x", "x"], ["y", "y", None], ["x", None, None]]) == 1.0
    # items with fewer than two ratings are skipped; none pairable -> nan
    assert math.isnan(gwet_ac1([["x", None], [None, "y"]]))


def test_ac1_uses_the_scale_categories_for_chance():
    units = [["low", "low"], ["low", "high"], ["high", "high"]]
    two = gwet_ac1(units, categories=["low", "high"])
    four = gwet_ac1(units, categories=["absent", "low", "medium", "high"])
    assert four > two  # more categories -> lower chance agreement
