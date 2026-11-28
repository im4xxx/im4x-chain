"""Spectral De-noise with Multires on (the chain) vs off ([denoise] multires = false): same sound.

Needs the RX 12 plugins. The real-recording test also needs tests/audio/Заводи 8 Malevich.flac
(not in git); it is skipped without it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import welch

from im4x_chain import rx_plugins
from test_audio_chain import SR, needs_rx_plugins, speechlike

RECORDING = Path(__file__).parent / "audio" / "Заводи 8 Malevich.flac"
OCTAVES = [63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]


def _rms_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(x ** 2) + 1e-30))


def _octaves_db(x: np.ndarray, sr: int) -> np.ndarray:
    f, p = welch(x, sr, nperseg=4096)
    return np.array([10 * np.log10(p[(f >= a) & (f < b)].mean() + 1e-30) for a, b in zip(OCTAVES, OCTAVES[1:])])


def _compare(x: np.ndarray, sr: int) -> dict[str, float]:
    on, _ = rx_plugins.spectral_denoise(x, sr)
    off, _ = rx_plugins.spectral_denoise(x, sr, multires=False)
    n = int(0.05 * sr)                                      # 50 ms frames of the input
    k = len(x) // n
    e = 10 * np.log10(np.mean(x[:k * n].reshape(k, n) ** 2, 1) + 1e-30)
    voice, pause = np.repeat(e > -40, n), np.repeat((e < -55) & (e > -100), n)   # -100: not cut-out zeros
    a, b = on.ravel()[:k * n], off.ravel()[:k * n]
    assert voice.sum() > 10 * sr and pause.sum() > 2 * sr
    return {
        "voice_level_db": abs(_rms_db(a[voice]) - _rms_db(b[voice])),
        "null_db": _rms_db((a - b)[voice]) - _rms_db(a[voice]),      # difference under the voice
        "voice_octave_db": float(np.abs(_octaves_db(a[voice], sr) - _octaves_db(b[voice], sr)).max()),
        "pause_level_db": abs(_rms_db(a[pause]) - _rms_db(b[pause])),
        "pause_octave_db": float(np.abs(_octaves_db(a[pause], sr) - _octaves_db(b[pause], sr)).max()),
    }


@needs_rx_plugins
def test_multires_off_sounds_the_same_on_speechlike_signal() -> None:
    x, _ = speechlike([-26, -22, -30, -24] * 6, noise_db=-62)
    x = x + np.random.default_rng(3).standard_normal(len(x)) * 10 ** (-62 / 20)   # noise under the voice too
    d = _compare(x, SR)
    assert d["voice_level_db"] < 0.1, d
    assert d["null_db"] < -35, d
    assert d["voice_octave_db"] < 0.5, d
    # Known difference: on white-ish noise the pauses keep ~1 dB more noise (-75 vs -76 dBFS),
    # up to 2.2 dB in the 4-8 kHz octave. Not seen on the real recording below.
    assert d["pause_level_db"] < 1.5, d
    assert d["pause_octave_db"] < 3.0, d


@needs_rx_plugins
@pytest.mark.skipif(not RECORDING.exists(), reason=f"{RECORDING.name} not present")
def test_multires_off_sounds_the_same_on_real_voice() -> None:
    y, sr = sf.read(str(RECORDING), dtype="float64")
    n = 10 * sr                                             # 2 min of 10 s blocks that are mostly voice
    x = np.concatenate([y[i:i + n] for i in range(0, len(y) - n, n) if np.mean(y[i:i + n] == 0) < 0.5][:12])
    d = _compare(x, sr)                                     # measured: 0.00 / -48.9 / 0.00 / 0.00 / 0.11
    assert d["voice_level_db"] < 0.05, d
    assert d["null_db"] < -40, d
    assert d["voice_octave_db"] < 0.3, d
    assert d["pause_level_db"] < 0.5, d
    assert d["pause_octave_db"] < 0.5, d
