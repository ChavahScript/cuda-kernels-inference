"""Pure parts of inference/check.py (TESTING T8.2): SNR and log-mel distance on made-up signals."""

import pytest

np = pytest.importorskip("numpy")  # in the dev group, so CI runs these; skips only without numpy
check = pytest.importorskip("inference.check")


def test_snr_known_value():
    ref = np.ones(100)
    test = ref + 0.1  # noise energy 100 * 0.01 = 1, signal energy 100 -> 20 dB
    assert check.snr_db(ref, test) == pytest.approx(20.0)


def test_snr_identical_is_infinite():
    x = np.arange(10, dtype=np.float32)
    assert check.snr_db(x, x) == float("inf")


def test_filterbank_shape_and_rows_nonzero():
    bank = check.mel_filterbank()
    assert bank.shape == (check.N_MELS, check.N_FFT // 2 + 1)
    assert (bank.sum(axis=1) > 0).all()


def test_logmel_distance_zero_for_equal_and_positive_for_louder():
    x = np.random.default_rng(0).normal(size=24_000)  # noise: every mel bin far above the floor
    assert check.logmel_distance(x, x) == 0.0
    # Doubling the amplitude adds exactly 20 log10(2) = 6.0206 dB to every bin.
    assert check.logmel_distance(x, 2 * x) == pytest.approx(6.0206, abs=1e-3)


def test_logmel_frame_count():
    assert check.log_mel(np.zeros(1024 + 256 * 3)).shape == (4, check.N_MELS)
