"""Tests for eegfm.tuh staging utilities (synthetic EDF fixtures; no corpus needed).

EDF-reading tests require pyedflib (used to *write* a tiny synthetic
fixture and read it back); they are skipped if it is not installed.
"""

import numpy as np
import pytest

from eegfm import tuh
from eegfm.data import CANONICAL_CHANNELS

pyedflib = pytest.importorskip("pyedflib")


def test_normalize_channel_name():
    """Raw TUH/BDF labels map to canonical 10-20 names; non-scalp labels drop."""
    assert tuh.normalize_channel_name("EEG FP1-REF") == "FP1"
    assert tuh.normalize_channel_name("EEG T3-REF") == "T3"
    assert tuh.normalize_channel_name("FP1-LE") == "FP1"
    assert tuh.normalize_channel_name("Fp2.") == "FP2"
    assert tuh.normalize_channel_name("T7") == "T3"  # 10-10 alias
    assert tuh.normalize_channel_name("P8") == "T6"  # 10-10 alias
    assert tuh.normalize_channel_name("ECG") is None
    assert tuh.normalize_channel_name("A1") is None
    assert tuh.normalize_channel_name("EEG EKG-REF") is None


def test_missing_corpus_raises_with_access_pointer(tmp_path):
    """An empty corpus root raises with a pointer to the access docs."""
    with pytest.raises(tuh.TUHDataNotFoundError) as excinfo:
        tuh.build_manifest(tmp_path / "empty")
    assert "docs/DATA_ACCESS.md" in str(excinfo.value)


def _write_synthetic_edf(path, channels, sfreq=128.0, seconds=6.0):
    """Write a tiny synthetic EDF fixture with one sinusoid per channel.

    Args:
        path: Destination EDF path.
        channels: Channel labels to write into the header.
        sfreq: Sampling rate in Hz.
        seconds: Recording duration in seconds.
    """
    n = int(sfreq * seconds)
    t = np.arange(n) / sfreq
    writer = pyedflib.EdfWriter(str(path), len(channels))
    headers = []
    for i, ch in enumerate(channels):
        headers.append(
            {
                "label": ch,
                "dimension": "uV",
                "sample_frequency": sfreq,
                "physical_min": -200.0,
                "physical_max": 200.0,
                "digital_min": -32768,
                "digital_max": 32767,
                "prefilter": "",
                "transducer": "",
            }
        )
        writer.setSignalHeader(i, headers[-1])
    data = np.stack(
        [50.0 * np.sin(2 * np.pi * 10 * t + i) for i in range(len(channels))]
    )
    writer.writeSamples(data)
    writer.close()


def test_window_recording_and_manifest(tmp_path):
    # TUH-style labels with -REF suffixes.
    """Staging a synthetic EDF yields standardized canonical-montage windows."""
    channels = [f"EEG {c}-REF" for c in CANONICAL_CHANNELS[:8]]
    edf = tmp_path / "sub-01" / "rec1.edf"
    edf.parent.mkdir(parents=True)
    _write_synthetic_edf(edf, channels)

    wins, info = tuh.window_recording(edf, target_sfreq=128.0, window_sec=1.0)
    assert wins.shape == (6, len(CANONICAL_CHANNELS), 128)
    assert wins.dtype == np.float32
    assert info["n_matched_channels"] == 8
    # Known channels are preserved (per-window standardized => non-zero),
    # unmeasured canonical channels are zero-filled.
    ch_std = wins.std(axis=(0, 2))
    assert (ch_std[:8] > 0.5).all()
    assert (ch_std[8:] == 0).all()

    manifest = tuh.build_manifest(tmp_path, target_sfreq=128.0, window_sec=1.0)
    assert len(manifest) == 1
    assert manifest.iloc[0]["status"] == "ok"
    assert manifest.iloc[0]["n_windows"] == 6

    out = tmp_path / "staged"
    tuh.prepare_corpus(tmp_path, out, target_sfreq=128.0, window_sec=1.0)
    data = np.load(out / "windows.npz")
    assert data["windows"].shape == (6, len(CANONICAL_CHANNELS), 128)
    assert (out / "manifest.csv").exists()


def test_resample_signal():
    """Polyphase resampling changes length; matching rates return the input."""
    x = np.random.default_rng(0).standard_normal((3, 256))
    y = tuh.resample_signal(x, 256.0, 128.0)
    assert y.shape == (3, 128)
    z = tuh.resample_signal(x, 128.0, 128.0)
    assert np.array_equal(z, x)


def _write_mixed_rate_edf(path, rates):
    """Write an EDF whose channels are declared at different sampling rates.

    Args:
        path: Destination EDF path.
        rates: One sampling rate in Hz per channel.
    """
    writer = pyedflib.EdfWriter(str(path), len(rates))
    for i, rate in enumerate(rates):
        writer.setSignalHeader(
            i,
            {
                "label": f"EEG C{i}-REF",
                "dimension": "uV",
                "sample_frequency": float(rate),
                "physical_min": -200.0,
                "physical_max": 200.0,
                "digital_min": -32768,
                "digital_max": 32767,
                "prefilter": "",
                "transducer": "",
            },
        )
    writer.writeSamples(
        [np.sin(np.arange(int(rate)) / 8.0) for rate in rates]
    )
    writer.close()


def test_read_edf_rejects_heterogeneous_sampling_rates(tmp_path):
    """A mixed-rate recording raises the documented error, not NumPy's.

    The reader must reject a recording whose channels do not share one
    sampling rate *before* it stacks the channels, because a mixed-rate
    recording has channels of different lengths and NumPy would otherwise
    raise an opaque shape error from inside the stack.
    """
    edf = tmp_path / "mixed_rate.edf"
    _write_mixed_rate_edf(edf, [128.0, 64.0])

    with pytest.raises(ValueError) as excinfo:
        tuh._read_edf_pyedflib(edf)

    message = str(excinfo.value)
    assert "heterogeneous sampling rates" in message
    assert "mixed_rate.edf" in message


def test_read_edf_truncates_channels_of_differing_length(monkeypatch, tmp_path):
    """Channels of differing length are truncated to the shortest one.

    A recording whose channels share one sampling rate but carry different
    numbers of samples is read by truncating every channel to the shortest,
    so the stacked array is rectangular. The EDF format ties a channel's
    length to its sampling rate, so the unequal-length case is staged with
    a stub reader that reports one shared rate and two channel lengths.
    """

    class StubReader:
        """Minimal stand-in for ``pyedflib.EdfReader`` with unequal channels."""

        signals_in_file = 2

        def __init__(self, path):
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def getSignalLabels(self):
            return ["EEG C0-REF", "EEG C1-REF"]

        def getSampleFrequency(self, index):
            return 128.0

        def getNSamples(self):
            return [200, 120]

        def readSignal(self, index):
            return np.zeros([200, 120][index], dtype=np.float64)

    monkeypatch.setattr(pyedflib, "EdfReader", StubReader)

    data, sfreq, labels = tuh._read_edf_pyedflib(tmp_path / "stub.edf")

    assert data.shape == (2, 120)
    assert sfreq == 128.0
    assert len(labels) == 2
