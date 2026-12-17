#!/usr/bin/env python3
"""Prepare the Japanese FLEURS train split for NASR's custom acoustic model.

The script downloads only the Japanese training split, extracts the same 40-D
log-mel/delta representation used by NASR's browser engine, and writes a
compressed NPZ plus a JSON manifest. It does not load or export pretrained
model weights and performs no remote inference.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import os
import unicodedata
from pathlib import Path
from itertools import islice

import numpy as np
from datasets import Audio, load_dataset

DATASET = "google/fleurs"
CONFIG = "ja_jp"
SPLIT = "train"
SAMPLE_RATE = 16000
FRAME = 400
HOP = 160
FFT = 512
BANDS = 20


def resample_linear(x: np.ndarray, source_rate: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if source_rate == SAMPLE_RATE:
        return x
    count = int(math.floor(len(x) * SAMPLE_RATE / source_rate))
    if count <= 0:
        return np.empty(0, dtype=np.float32)
    positions = np.arange(count, dtype=np.float64) * source_rate / SAMPLE_RATE
    left = np.floor(positions).astype(np.int64)
    frac = (positions - left).astype(np.float32)
    right = np.minimum(left + 1, len(x) - 1)
    return (x[left] * (1.0 - frac) + x[right] * frac).astype(np.float32)


def mel_filters() -> np.ndarray:
    hz_to_mel = lambda hz: 2595.0 * math.log10(1.0 + hz / 700.0)
    mel_to_hz = lambda mel: 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    low, high = hz_to_mel(40.0), hz_to_mel(SAMPLE_RATE / 2)
    points = [mel_to_hz(low + (high - low) * i / (BANDS + 1)) for i in range(BANDS + 2)]
    frequencies = np.arange(FFT // 2 + 1) * SAMPLE_RATE / FFT
    filters = np.zeros((BANDS, FFT // 2 + 1), dtype=np.float32)
    for band in range(BANDS):
        left, center, right = points[band:band + 3]
        rising = (frequencies >= left) & (frequencies <= center)
        falling = (frequencies > center) & (frequencies <= right)
        filters[band, rising] = (frequencies[rising] - left) / (center - left)
        filters[band, falling] = (right - frequencies[falling]) / (right - center)
    return filters


FILTERS = mel_filters()
WINDOW = np.hanning(FRAME).astype(np.float32)


def extract_features(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    waveform = resample_linear(audio, int(sample_rate))
    if len(waveform) < FRAME:
        raise ValueError("audio shorter than 25 ms")
    starts = range(0, len(waveform) - FRAME + 1, HOP)
    frames = []
    for start in starts:
        frame = np.zeros(FFT, dtype=np.float32)
        frame[:FRAME] = waveform[start:start + FRAME] * WINDOW
        spectrum = np.fft.rfft(frame)
        power = (spectrum.real ** 2 + spectrum.imag ** 2) / FFT
        energy = np.log(1e-10 + FILTERS @ power.astype(np.float32))
        frames.append(energy.astype(np.float32))
    matrix = np.stack(frames)
    means = matrix.mean(axis=0)
    stds = np.sqrt(((matrix - means) ** 2).mean(axis=0)) + 1e-4
    normalized = np.clip((matrix - means) / stds, -4, 4)
    previous = matrix[np.maximum(np.arange(len(matrix)) - 1, 0)]
    following = matrix[np.minimum(np.arange(len(matrix)) + 1, len(matrix) - 1)]
    delta = np.clip((following - previous) / (2.0 * stds), -4, 4)
    return np.concatenate([normalized, delta], axis=1).astype(np.float32)


def normalize_text(text: str) -> str:
    return re.sub(r"[\t\r\n ]+", " ", unicodedata.normalize("NFKC", str(text))).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/fleurs-ja")
    parser.add_argument("--limit", type=int, default=120, help="Maximum streamed FLEURS examples (default: 120)")
    parser.add_argument("--reazon-limit", type=int, default=120, help="Maximum streamed ReazonSpeech tiny examples (default: 120)")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(DATASET, CONFIG, split=SPLIT, streaming=True)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))
    # Stream only the requested number of records instead of downloading the full split.
    rows = islice(dataset, max(1, args.limit)) if args.limit > 0 else iter(dataset)

    sequences: list[np.ndarray] = []
    texts: list[str] = []
    source_ids: list[str] = []
    skipped: list[dict[str, str]] = []
    for index, row in enumerate(rows):
        try:
            audio = row["audio"]
            sequence = extract_features(audio["array"], audio["sampling_rate"])
            text = normalize_text(row["transcription"])
            if not text:
                raise ValueError("empty transcript")
            sequences.append(sequence)
            texts.append(text)
            source_ids.append(str(row.get("id", index)))
        except Exception as exc:
            skipped.append({"index": str(index), "reason": str(exc)})

    if not sequences:
        raise RuntimeError("No usable FLEURS training examples were prepared.")

    np.savez_compressed(
        output / "nasr_fleurs_ja_train.npz",
        sequences=np.array(sequences, dtype=object),
        texts=np.array(texts, dtype=object),
        source_ids=np.array(source_ids, dtype=object),
    )
    manifest = {
        "dataset": DATASET,
        "config": CONFIG,
        "split": SPLIT,
        "dataset_license": "CC-BY-4.0",
        "dataset_home": "https://huggingface.co/datasets/google/fleurs",
        "sample_rate": SAMPLE_RATE,
        "feature": "NASR log-mel 20 bands + normalized temporal delta (40 dimensions)",
        "frame_length_ms": 25,
        "frame_hop_ms": 10,
        "examples_prepared": len(sequences),
        "streaming": True,
        "requested_limit": args.limit,
        "examples_skipped": len(skipped),
        "skipped": skipped,
        "text_field": "transcription",
        "audio_field": "audio",
        "pretrained_weights_used": False,
        "remote_inference_used": False,
        "prepared_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
    }
    # ReazonSpeech is hosted separately from Hugging Face. Its metadata endpoint
    # can time out independently, so retry it without discarding usable FLEURS data.
    import time
    reazon_token = os.environ.get("HF_TOKEN", "").strip()
    reazon_used = 0
    reazon_error = None
    if args.reazon_limit > 0:
        if not reazon_token:
            reazon_error = "HF_TOKEN is not configured; ReazonSpeech was skipped."
        else:
            for attempt in range(1, 4):
                pending_sequences: list[np.ndarray] = []
                pending_texts: list[str] = []
                pending_ids: list[str] = []
                try:
                    reazon = load_dataset(
                        "reazon-research/reazonspeech", "tiny", split="train",
                        streaming=True, trust_remote_code=True, token=reazon_token,
                    )
                    reazon = reazon.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))
                    for index, row in enumerate(islice(reazon, args.reazon_limit)):
                        audio = row["audio"]
                        sequence = extract_features(audio["array"], audio["sampling_rate"])
                        text = normalize_text(row["transcription"])
                        if not text:
                            continue
                        pending_sequences.append(sequence)
                        pending_texts.append(text)
                        pending_ids.append("reazonspeech:" + str(row.get("name", index)))
                    sequences.extend(pending_sequences)
                    texts.extend(pending_texts)
                    source_ids.extend(pending_ids)
                    reazon_used = len(pending_sequences)
                    reazon_error = None
                    break
                except Exception as exc:
                    reazon_error = f"attempt {attempt}/3: {type(exc).__name__}: {exc}"
                    print(f"WARNING: ReazonSpeech unavailable ({reazon_error})")
                    if attempt < 3:
                        time.sleep(5 * attempt)

    np.savez_compressed(
        output / "nasr_fleurs_ja_train.npz",
        sequences=np.array(sequences, dtype=object),
        texts=np.array(texts, dtype=object),
        source_ids=np.array(source_ids, dtype=object),
    )
    manifest.update({
        "datasets": [
            {"dataset": DATASET, "config": CONFIG, "split": SPLIT, "license": "CC-BY-4.0", "examples_limit": args.limit},
            {"dataset": "reazon-research/reazonspeech", "config": "tiny", "split": "train", "license": "CDLA-Sharing-1.0", "legal_use_restriction": "Japanese Copyright Act Article 30-4 only", "examples_limit": args.reazon_limit, "examples_prepared": reazon_used, "error": reazon_error}
        ],
        "examples_prepared_total": len(sequences),
        "reazonspeech_examples_prepared": reazon_used
    })
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("examples_prepared", "examples_skipped", "feature", "dataset_license")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
