"""Causal RSR frontend; numerical reference matching engine/streaming-core.js."""
from __future__ import annotations

import math
import wave
from pathlib import Path
import numpy as np

RATE, WINDOW, HOP, FFT, BANDS = 16000, 400, 160, 512, 40
FEATURE = "logmel40-stack2-v1"


def area_resample(audio: np.ndarray, rate: int) -> np.ndarray:
    if not 8000 <= rate <= 192000:
        raise ValueError("Unsupported sample rate")
    x = np.nan_to_num(np.asarray(audio, dtype=np.float64).reshape(-1), nan=0, posinf=0, neginf=0)
    x = np.clip(x, -1, 1)
    if rate == RATE or not x.size:
        return x.astype(np.float32)
    count = math.ceil(len(x) * RATE / rate)
    bounds = np.minimum(np.arange(count + 1, dtype=np.float64) * rate / RATE, len(x))
    index = np.floor(bounds).astype(np.int64)
    integral = np.concatenate(([0.], np.cumsum(x)))
    fraction = bounds - index
    values = integral[index] + fraction * x[np.minimum(index, len(x) - 1)]
    width = np.diff(bounds)
    return (np.diff(values) / width).astype(np.float32)


def mel_filters() -> np.ndarray:
    hz_to_mel = lambda x: 2595 * np.log10(1 + x / 700)
    points = 700 * (10 ** (np.linspace(hz_to_mel(40), hz_to_mel(8000), BANDS + 2) / 2595) - 1)
    freqs = np.arange(FFT // 2 + 1) * RATE / FFT
    return np.array([np.maximum(0, np.minimum((freqs - a) / (b - a), (c - freqs) / (c - b)))
                     for a, b, c in zip(points, points[1:], points[2:])])


FILTERS = mel_filters()
WINDOW_FN = np.hanning(WINDOW)


def extract_raw(audio: np.ndarray, rate: int) -> np.ndarray:
    x = area_resample(audio, rate)
    if not x.size:
        return np.empty((0, BANDS * 2), dtype=np.float32)
    count = 1 + max(0, math.ceil((len(x) - WINDOW) / HOP))
    total = (count - 1) * HOP + WINDOW
    x = np.pad(x, (0, total - len(x)))
    windows = np.lib.stride_tricks.sliding_window_view(x, WINDOW)[::HOP]
    power = np.abs(np.fft.rfft(windows * WINDOW_FN, n=FFT)) ** 2 / FFT
    mel = np.log(1e-10 + power @ FILTERS.T).astype(np.float32)
    if len(mel) % 2:
        mel = np.concatenate((mel, mel[-1:]))
    return mel.reshape(-1, BANDS * 2)


def normalize_features(raw: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.clip((raw.reshape(-1, BANDS) - mean) / std, -8, 8).reshape(-1, BANDS * 2).astype(np.float32)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as f:
        rate, channels, count = f.getframerate(), f.getnchannels(), f.getnframes()
        if f.getsampwidth() != 2 or f.getcomptype() != "NONE":
            raise ValueError("Expected uncompressed 16-bit PCM WAV")
        if not 0 < count <= 60 * rate:
            raise ValueError("Expected an utterance of at most 60 seconds")
        audio = np.frombuffer(f.readframes(count), dtype="<i2").reshape(-1, channels)
        return (audio.mean(axis=1) / 32768).astype(np.float32), rate
