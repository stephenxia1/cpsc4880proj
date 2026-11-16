import pytest

from .phi4 import parse_ratings


def test_labels_and_echoed_lines_variations():
    assert parse_ratings("1. **Completely**\nEchoed question line?\n- Not at all.\nMostly", 3) == [
        "Completely", "Not at all", "Mostly"]


@pytest.mark.parametrize("text,count", [
    ("Completely\nMostly", 1), ("", 1), ("Answer: Completely", 1),
])
def test_reject_wrong_count(text, count):
    with pytest.raises(ValueError):
        parse_ratings(text, count)
