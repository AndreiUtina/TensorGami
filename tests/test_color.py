from __future__ import annotations

import pytest

from tensorgami.style.color import BLACK, WHITE, Color


def test_hex_round_trip_and_short_form():
    assert Color.from_hex("#1D4ED8").hex == "#1d4ed8"
    assert Color.from_hex("#fff") == WHITE


def test_invalid_hex_is_rejected():
    with pytest.raises(ValueError):
        Color.from_hex("#12345")


def test_contrast_ratio_matches_wcag_reference_values():
    assert WHITE.contrast_ratio(BLACK) == pytest.approx(21.0)
    assert WHITE.contrast_ratio(WHITE) == pytest.approx(1.0)
    # WCAG reference: #767676 on white is just above 4.5:1
    assert Color.from_hex("#767676").contrast_ratio(WHITE) == pytest.approx(4.54, abs=0.01)
