#!/usr/bin/env python3
"""Check that the test count this repository documents matches the suite.

The documents in this repository quote how many tests the suite contains
("17 passed" in the validation record of ``docs/RESULTS.md``, and the
verification status of the root ``results.md``). Nothing compared those
quotes with the suite that actually runs, so a test that was deleted,
renamed or silently skipped left the documents stating a count that had
stopped being true.

This script **collects** the suite with pytest and compares the number of
collected tests with the counts the documents quote. Collecting rather
than counting test functions keeps the check honest: a test that pytest
cannot collect is not a passing test, and a skipped module contributes
no passing tests either.

Two kinds of quote are handled differently:

* The **current** claim — the newest row of the validation record in
  ``docs/RESULTS.md`` (records are appended chronologically, so the last
  row describes the tree as it stands now) and the live marker in the root
  ``results.md`` — must equal the collected count.
* **Dated records of past runs** — the earlier validation rows, which name
  the commit they measured — are exempt. The exemption is printed on every
  run, so it is never mistaken for a silently ignored discrepancy.

Usage:
    python tools/check_test_count.py

Exit codes:
    0: The current documented count matches the collected count.
    1: The counts disagree.
    2: The check could not run (pytest missing, expected quote absent, ...).
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# The live marker in the root verification record: a sentence stating how
# many tests the suite currently collects.
LIVE_MARKER = re.compile(r"The suite now collects \*\*(\d+)\*\* tests")


def collect_test_count() -> int:
    """Collect the suite and return the number of tests pytest reports.

    Returns:
        The number of tests pytest collected.

    Raises:
        RuntimeError: If pytest is unavailable or its output cannot be read.
    """
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    match = re.search(r"(\d+) tests? collected", proc.stdout)
    if match is None:
        raise RuntimeError(
            "could not read a collected-test count from pytest output: "
            f"{proc.stdout[-2000:]!r}",
        )
    return int(match.group(1))


def validation_rows(doc_path: Path) -> list[tuple[str, int]]:
    """Return the validation-record rows of a results document.

    Args:
        doc_path: Path of the document to read.

    Returns:
        A list of (commit, count) pairs, one per validation row, in the
        order the rows appear.

    Raises:
        RuntimeError: If the document cannot be read or has no such table.
    """
    try:
        text = doc_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"could not read {doc_path}: {exc}") from exc

    rows: list[tuple[str, int]] = []
    for line in text.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        commit = re.search(r"\| `([0-9a-f]{7})` \|", line)
        count = re.search(r"\|\s*(\d+) passed,", line)
        if commit is not None and count is not None:
            rows.append((commit.group(1), int(count.group(1))))
    if not rows:
        raise RuntimeError(f"{doc_path} has no validation-record rows")
    return rows


def live_count(doc_path: Path) -> int:
    """Return the live test-count marker of a verification record.

    Args:
        doc_path: Path of the document to read.

    Returns:
        The count stated by the live marker.

    Raises:
        RuntimeError: If the document cannot be read or has no marker.
    """
    try:
        text = doc_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"could not read {doc_path}: {exc}") from exc
    match = LIVE_MARKER.search(text)
    if match is None:
        raise RuntimeError(f"{doc_path} has no live test-count marker")
    return int(match.group(1))


def main() -> int:
    """Compare the collected test count with the counts the docs quote.

    Returns:
        0 if every current documented count matches the collected count, 1
        if any of them disagrees, and 2 if the check could not run.
    """
    try:
        collected = collect_test_count()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Collected {collected} tests from the suite.")

    failures = 0
    checked = 0

    results_doc = REPO_ROOT / "docs" / "RESULTS.md"
    try:
        rows = validation_rows(results_doc)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    # The rows are appended chronologically, so the last one is the record
    # of the tree as it stands now; the earlier ones measure past commits.
    for commit, count in rows[:-1]:
        print(
            f"Exempt (dated record of a past run at {commit}): "
            f"docs/RESULTS.md quotes {count} passed.",
        )
    current_commit, current_count = rows[-1]
    checked += 1
    if current_count != collected:
        failures += 1
        print(
            f"MISMATCH: docs/RESULTS.md quotes {current_count} passed "
            f"(validation row at {current_commit}) but the suite collects "
            f"{collected} tests.",
            file=sys.stderr,
        )

    results_root = REPO_ROOT / "results.md"
    try:
        root_count = live_count(results_root)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    checked += 1
    if root_count != collected:
        failures += 1
        print(
            f"MISMATCH: results.md states {root_count} tests but the suite "
            f"collects {collected} tests.",
            file=sys.stderr,
        )

    if failures:
        print(
            f"FAILED: {failures} documented count(s) disagree with the "
            "suite.",
            file=sys.stderr,
        )
        return 1

    print(f"OK: {checked} current count(s) match the suite.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
