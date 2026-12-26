"""Tests for the deterministic public-demo pretraining-loss figure contract."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "figures" / "make_public_demo_loss_figure.py"
SOURCE_CSV = REPO_ROOT / "reports" / "pretrain_history_eegmmidb.csv"
COMMITTED_SVG = REPO_ROOT / "docs" / "figures" / "03-public-demo-pretraining-loss.svg"
COMMITTED_CAPTION = (
    REPO_ROOT / "docs" / "figures" / "03-public-demo-pretraining-loss-caption.md"
)


def _run_figure_script(*args: object) -> subprocess.CompletedProcess[str]:
    """Run the figure generator as a subprocess.

    Args:
        *args: Command-line arguments passed after the script path.

    Returns:
        The completed process with captured text output.
    """
    return subprocess.run(
        [sys.executable, str(SCRIPT), *[str(arg) for arg in args]],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_committed_loss_figure_and_caption_are_fresh():
    """The committed SVG and caption match the committed source CSV exactly."""
    proc = _run_figure_script("--check")

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert str(COMMITTED_SVG) in proc.stdout
    assert str(COMMITTED_CAPTION) in proc.stdout
    assert proc.stdout.count("OK:") == 2


def test_loss_figure_regeneration_is_byte_deterministic(tmp_path):
    """Generating the figure twice gives byte-identical SVG and caption files."""
    svg = tmp_path / "loss.svg"
    caption = tmp_path / "caption.md"

    first = _run_figure_script("--out-svg", svg, "--out-caption", caption)
    assert first.returncode == 0, first.stdout + first.stderr
    first_bytes = (svg.read_bytes(), caption.read_bytes())

    second = _run_figure_script("--out-svg", svg, "--out-caption", caption)
    assert second.returncode == 0, second.stdout + second.stderr
    assert (svg.read_bytes(), caption.read_bytes()) == first_bytes
    assert "Unchanged:" in second.stdout


def test_committed_loss_figure_carries_source_values_and_scope_label():
    """The committed SVG exposes measured CSV values and the validation scope."""
    source_digest = hashlib.sha256(SOURCE_CSV.read_bytes()).hexdigest()
    svg_text = COMMITTED_SVG.read_text(encoding="utf-8")

    assert f"source_sha256: {source_digest}" in svg_text
    assert "Epoch 1: MSE 0.9808" in svg_text
    assert "Epoch 15: MSE 0.9326" in svg_text
    assert "PhysioNet eegmmidb validation; not a TUH corpus result" in svg_text


def test_figure_generator_rejects_bad_csv_schema(tmp_path):
    """A CSV with missing or extra columns is rejected before rendering."""
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("epoch,mse,extra\n1,0.9,x\n", encoding="utf-8")

    proc = _run_figure_script(
        "--csv", bad_csv,
        "--out-svg", tmp_path / "out.svg",
        "--out-caption", tmp_path / "out.md",
    )

    assert proc.returncode == 1
    assert "exactly the columns epoch,mse" in proc.stderr
    assert not (tmp_path / "out.svg").exists()
    assert not (tmp_path / "out.md").exists()


def test_figure_generator_rejects_non_monotonic_epochs(tmp_path):
    """Duplicate or decreasing epochs fail closed instead of plotting."""
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("epoch,mse\n1,0.9\n1,0.8\n", encoding="utf-8")

    proc = _run_figure_script(
        "--csv", bad_csv,
        "--out-svg", tmp_path / "out.svg",
        "--out-caption", tmp_path / "out.md",
    )

    assert proc.returncode == 1
    assert "unique and strictly increasing" in proc.stderr


def test_figure_generator_rejects_non_finite_mse(tmp_path):
    """A non-finite loss value cannot silently reach a paper figure."""
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("epoch,mse\n1,0.9\n2,nan\n", encoding="utf-8")

    proc = _run_figure_script(
        "--csv", bad_csv,
        "--out-svg", tmp_path / "out.svg",
        "--out-caption", tmp_path / "out.md",
    )

    assert proc.returncode == 1
    assert "finite and non-negative" in proc.stderr
