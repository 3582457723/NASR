#!/usr/bin/env python3
"""Train a new causal RSR model from local, labeled PCM16 WAV files.
No pretrained model, remote inference, or automatic dataset download is used."""
from __future__ import annotations

import argparse
import base64
import json
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch
from torch import nn
from streaming_features import RATE, BANDS, FEATURE, extract_raw, normalize_features, read_wav

BLANK, UNK = "<blank>", "<unk>"


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def load_rows(manifest: Path, max_train: int, max_validation: int):
    data = {"train": [], "validation": []}
    seen = set()
    limits = {"train": max_train, "validation": max_validation}
    with manifest.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            split = row["split"]
            if split not in data:
                raise ValueError(f"Line {line_number}: split must be train or validation")
            path = (manifest.parent / row["audio"]).resolve()
            text = normalize_text(row["text"])
            if path in seen:
                raise ValueError(f"Duplicate WAV path across manifest: {path}")
            seen.add(path)
            if not text or len(data[split]) >= limits[split]:
                continue
            audio, rate = read_wav(path)
            raw = extract_raw(audio, rate)
            if len(raw) < len(text) + sum(a == b for a, b in zip(text, text[1:])):
                continue
            data[split].append((raw, text))
    if len(data["train"]) < 2 or not data["validation"]:
        raise ValueError("Need at least two training utterances and one disjoint validation utterance.")
    return data


class CausalModel(nn.Module):
    def __init__(self, vocab_size, hidden, layers):
        super().__init__()
        self.gru = nn.GRU(BANDS * 2, hidden, layers, batch_first=True)
        self.projection = nn.Linear(hidden, vocab_size)

    def forward(self, inputs):
        encoded, _ = self.gru(inputs)
        return self.projection(encoded).log_softmax(dim=-1)


def batches(rows, size, shuffle):
    order = list(range(len(rows)))
    if shuffle:
        random.shuffle(order)
    for offset in range(0, len(order), size):
        group = [rows[i] for i in order[offset:offset+size]]
        lengths = torch.tensor([len(x) for x, _, _ in group], dtype=torch.long)
        targets = torch.tensor([v for _, y, _ in group for v in y], dtype=torch.long)
        target_lengths = torch.tensor([len(y) for _, y, _ in group], dtype=torch.long)
        padded = torch.zeros((len(group), int(lengths.max()), BANDS * 2))
        for i, (x, _, _) in enumerate(group):
            padded[i, :len(x)] = torch.from_numpy(x)
        yield padded, targets, lengths, target_lengths, [text for _, _, text in group]


def decode(ids, vocabulary):
    out, previous = [], -1
    for i in ids:
        if i != 0 and i != previous:
            out.append("�" if vocabulary[i] == UNK else vocabulary[i])
        previous = i
    return "".join(out)


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def encode_tensor(t):
    a = np.asarray(t.detach().cpu().numpy(), dtype="<f4")
    if not np.isfinite(a).all():
        raise ValueError("Non-finite model weights")
    return {"shape": list(a.shape), "f32le": base64.b64encode(a.tobytes()).decode("ascii")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--output", type=Path, default=Path("engine/models/rsr-stream-v1.json"))
    p.add_argument("--max-train", type=int, default=2000)
    p.add_argument("--max-validation", type=int, default=200)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261222)
    args = p.parse_args()
    if min(args.max_train, args.max_validation, args.epochs, args.batch_size, args.threads) < 1 or not 1 <= args.hidden <= 512 or not 1 <= args.layers <= 4:
        p.error("Invalid training parameters")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    data = load_rows(args.manifest, args.max_train, args.max_validation)
    vocabulary = [BLANK, UNK] + sorted({ch for _, text in data["train"] for ch in text})
    if len(vocabulary) > 8000:
        raise ValueError("Vocabulary exceeds browser model limit (8000)")
    lookup = {ch: i for i, ch in enumerate(vocabulary)}
    n = 0
    sums = np.zeros(BANDS, dtype=np.float64)
    squared = np.zeros(BANDS, dtype=np.float64)
    for features, _ in data["train"]:
        rows = features.reshape(-1, BANDS).astype(np.float64)
        n += len(rows)
        sums += rows.sum(0)
        squared += (rows * rows).sum(0)
    mean = (sums / n).astype(np.float32)
    std = np.maximum(np.sqrt(np.maximum(squared / n - (sums / n) ** 2, 0)), 1e-3).astype(np.float32)
    ready = {}
    for split, rows in data.items():
        ready[split] = []
        for raw, text in rows:
            targets = [lookup.get(ch, 1) for ch in text]
            min_frames = len(targets) + sum(a == b for a,b in zip(targets, targets[1:]))
            if len(raw) >= min_frames:
                ready[split].append((normalize_features(raw, mean, std), targets, text))
    data.clear()
    if not all(ready.values()):
        raise ValueError("No CTC-compatible examples in a split")
    model = CausalModel(len(vocabulary), args.hidden, args.layers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=False)
    best_cer, best_state, best = float("inf"), None, None
    history = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        count = 0
        for x, y, lengths, target_lengths, _ in batches(ready["train"], args.batch_size, True):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x).transpose(0, 1), y, lengths, target_lengths)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite CTC loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total += float(loss.detach()) * len(x)
            count += len(x)
        model.eval()
        errors = chars = empty = val_count = 0
        with torch.no_grad():
            for x, _, lengths, _, texts in batches(ready["validation"], args.batch_size, False):
                ids = model(x).argmax(-1)
                for i, ref in enumerate(texts):
                    prediction = decode(ids[i, :int(lengths[i])].tolist(), vocabulary)
                    errors += edit_distance(prediction, ref)
                    chars += len(ref)
                    empty += not prediction
                    val_count += 1
        cer = errors / max(1, chars)
        metrics = {"epoch": epoch+1, "loss": total/count, "greedy_validation_cer": cer, "empty_rate": empty/val_count}
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
        if cer < best_cer:
            best_cer, best = cer, metrics
            best_state = {k: v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    layers = []
    for i in range(args.layers):
        layers.append({name: encode_tensor(getattr(model.gru, f"{name}_l{i}"))
                       for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")})
    exported = {
        "kind": "rsr-causal-gru-ctc-v1", "version": 1, "feature": FEATURE, "sampleRate": RATE,
        "blankId": 0, "vocabulary": vocabulary, "hiddenSizes": [args.hidden] * args.layers,
        "normalization": {"mean": mean.tolist(), "std": std.tolist()}, "layers": layers,
        "projection": {"weight": encode_tensor(model.projection.weight), "bias": encode_tensor(model.projection.bias)},
        "training": {"train_examples": len(ready["train"]), "validation_examples": len(ready["validation"]),
                     "best": best, "history": history, "pretrained_weights_used": False,
                     "status": "research-only"}
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(exported, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "bytes": args.output.stat().st_size, "best": best}))


if __name__ == "__main__":
    main()
