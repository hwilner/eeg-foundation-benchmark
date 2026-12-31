"""Tests for the Paper 1 manuscript outline integrity contract.

The outline of ``docs/MANUSCRIPT_OUTLINE.md`` is a draft that maps claims to
committed artifacts. These tests keep that mapping honest: the outline must
state the series position, request scientific owner review, reference only
paths and table/figure anchors that actually exist in the repository, and
fail closed if a TUH-task metric value ever appears before the gated
benchmark chain (#4 -> #5 -> #10/#12 -> #13) has produced one.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTLINE = REPO_ROOT / "docs" / "MANUSCRIPT_OUTLINE.md"
RESULTS_DOC = REPO_ROOT / "docs" / "RESULTS.md"
README = REPO_ROOT / "README.md"

# Backtick-quoted repository paths the outline claims to cite.
PATH_REF = re.compile(r"`((?:docs|reports|figures|src|scripts|tests|tools)/[^`]+)`")
# Table/Figure anchors, including ranges such as "Tables 1-2".
ANCHOR_REF = re.compile(r"\b(Table|Figure)s?\s+(\d+)(?:\s*[\u2013-]\s*(\d+))?")
# A decimal metric value on a line that names a TUH task.
TUH_METRIC = re.compile(r"\bTU(?:SZ|AB|EV)\b.*\b0\.\d+")


def _outline_text() -> str:
    """Read the manuscript outline.

    Returns:
        The outline text, or an empty string if the file is missing.
    """
    try:
        return OUTLINE.read_text(encoding="utf-8")
    except OSError:
        return ""


def _committed_captions() -> set[tuple[str, int]]:
    """Collect the table/figure anchors committed in the results docs.

    Returns:
        A set of (kind, number) pairs, one per captioned table or figure
        found in ``docs/RESULTS.md`` or ``README.md``.
    """
    captions: set[tuple[str, int]] = set()
    for doc in (RESULTS_DOC, README):
        text = doc.read_text(encoding="utf-8")
        for kind, number in re.findall(r"\*(Table|Figure)\s+(\d+)\.", text):
            captions.add((kind, int(number)))
    return captions


def _outline_anchors() -> set[tuple[str, int]]:
    """Expand every table/figure reference in the outline into anchors.

    Returns:
        A set of (kind, number) pairs, with ranges such as "Tables 1-2"
        expanded to their individual anchors.
    """
    anchors: set[tuple[str, int]] = set()
    for kind, first, last in ANCHOR_REF.findall(_outline_text()):
        start = int(first)
        stop = int(last) if last else start
        anchors.update((kind, number) for number in range(start, stop + 1))
    return anchors


def test_outline_exists_with_top_level_heading():
    """The outline file exists, is non-trivial, and starts with a heading."""
    text = _outline_text()

    assert OUTLINE.is_file(), "docs/MANUSCRIPT_OUTLINE.md is missing"
    assert text.startswith("# "), "outline must start with a top-level heading"
    assert len(text.splitlines()) > 50, "outline must be section-by-section"


def test_outline_states_series_position():
    """The outline states that the paper is Paper 1 of 4."""
    text = _outline_text()

    assert "Paper 1 of 4" in text


def test_outline_requests_owner_review_and_bars_submission():
    """Scientific owner review is requested and submission is barred."""
    text = _outline_text()

    assert "scientific owner review" in text.lower()
    assert "no submission" in text.lower()


def test_outline_references_only_existing_repo_paths():
    """Every backtick-quoted repository path in the outline exists."""
    references = sorted(set(PATH_REF.findall(_outline_text())))

    assert references, "outline should cite concrete repository artifacts"
    missing = [ref for ref in references if not (REPO_ROOT / ref).exists()]
    assert not missing, f"outline cites paths that do not exist: {missing}"


def test_outline_cites_only_committed_table_and_figure_anchors():
    """Every cited table/figure anchor exists in the committed documents."""
    anchors = _outline_anchors()
    captions = _committed_captions()

    assert anchors, "outline should cite committed tables and figures"
    missing = sorted(
        f"{kind} {number}"
        for kind, number in anchors
        if (kind, number) not in captions
    )
    assert not missing, f"outline cites anchors with no committed caption: {missing}"


def test_outline_contains_no_tuh_metric_claim():
    """No TUH-task line may carry a metric value before the gated chain runs."""
    offenders = [
        line
        for line in _outline_text().splitlines()
        if TUH_METRIC.search(line)
    ]

    assert not offenders, (
        "TUAB/TUSZ/TUEV metric values are gated on the open benchmark chain: "
        f"{offenders}"
    )
    assert "pending" in _outline_text().lower()
