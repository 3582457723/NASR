#!/usr/bin/env python3
"""Train NASR's own BiGRU-CTC weights from prepared FLEURS features.

The recurrent equations intentionally match NASR's JavaScript GRU implementation:
n = tanh(Wxn*x + Whn*(r*h) + bn), h = (1-z)*n + z*h.
No pretrained checkpoints are loaded.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import regex as grapheme
import torch
from torch import nn
from torch.nn import functional as F

PAD, BLANK, UNK = "<PAD>", "<BLANK>", "<UNK>"


def normalize(text: str) -> str:
    return re.sub(r"[\t\r\n ]+", " ", unicodedata.normalize("NFKC", text)).strip()


def tokens(text: str) -> list[str]:
    return grapheme.findall(r"\X", normalize(text))


class NASRDirection(nn.Module):
    def __init__(self, input_size: int, hidden: int):
        super().__init__()
        sx, sh = input_size ** -0.5, hidden ** -0.5
        for gate in ("r", "z", "n"):
            wx = nn.Parameter(torch.empty(hidden, input_size).uniform_(-sx, sx))
            wh = nn.Parameter(torch.empty(hidden, hidden).uniform_(-sh, sh))
            self.register_parameter("wx" + gate, wx)
            self.register_parameter("wh" + gate, wh)
            self.register_parameter("b" + gate, nn.Parameter(torch.zeros(hidden)))

    def run(self, sequence: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        hidden = self.br.new_zeros(self.br.shape)
        output: list[torch.Tensor | None] = [None] * sequence.shape[0]
        order = range(sequence.shape[0] - 1, -1, -1) if reverse else range(sequence.shape[0])
        for t in order:
            x = sequence[t]
            reset = torch.sigmoid(F.linear(x, self.wxr) + F.linear(hidden, self.whr, self.br))
            update = torch.sigmoid(F.linear(x, self.wxz) + F.linear(hidden, self.whz, self.bz))
            candidate = torch.tanh(F.linear(x, self.wxn) + F.linear(reset * hidden, self.whn, self.bn))
            hidden = (1.0 - update) * candidate + update * hidden
            output[t] = hidden
        return torch.stack(output)  # type: ignore[arg-type]


class NASRBiGRUCTC(nn.Module):
    def __init__(self, vocab_size: int, input_size: int = 40, hidden: int = 24):
        super().__init__()
        self.fw = NASRDirection(input_size, hidden)
        self.bw = NASRDirection(input_size, hidden)
        self.why = nn.Parameter(torch.empty(vocab_size, hidden * 2).uniform_(-(hidden * 2) ** -0.5, (hidden * 2) ** -0.5))
        self.by = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        forward = self.fw.run(sequence, False)
        backward = self.bw.run(sequence, True)
        joined = torch.cat((forward, backward), dim=1)
        logits = F.linear(joined, self.why, self.by)
        logits = logits.clone()
        logits[:, 0] = -1e9
        logits[:, 2] = -1e9
        return F.log_softmax(logits, dim=1)


def export_direction(direction: NASRDirection) -> dict:
    return {name: getattr(direction, name).detach().cpu().tolist()
            for name in ("wxr", "whr", "br", "wxz", "whz", "bz", "wxn", "whn", "bn")}


def greedy_decode(log_probs: torch.Tensor, vocabulary: list[str]) -> str:
    ids = log_probs.argmax(dim=1).tolist()
    output, previous = [], -1
    for token_id in ids:
        if token_id > 1 and token_id != previous and token_id < len(vocabulary):
            output.append(vocabulary[token_id])
        previous = token_id
    return "".join(output)


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def build_lm(texts: list[str], vocabulary: list[str]) -> dict:
    allowed = set(vocabulary[3:])
    counts: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    for text in texts:
        previous = "^"
        for token in tokens(text):
            if token not in allowed:
                continue
            counts[previous + "\u0000" + token] += 1
            totals[previous] += 1
            previous = token
    return {"kind": "nasr-char-bigram-v1", "counts": dict(counts),
            "totals": dict(totals), "vocabulary": vocabulary[3:]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="artifacts/fleurs-ja/nasr_fleurs_ja_train.npz")
    parser.add_argument("--output", default="artifacts/nasr-initial-model.json")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--hidden", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)

    archive = np.load(args.data, allow_pickle=True)
    sequences = [np.asarray(item, dtype=np.float32) for item in archive["sequences"]]
    texts = [normalize(str(item)) for item in archive["texts"]]
    source_ids = [str(item) for item in archive["source_ids"]] if "source_ids" in archive.files else ["unknown"] * len(texts)
    source_counts = {"google/fleurs": sum(not item.startswith("reazonspeech:") for item in source_ids), "reazon-research/reazonspeech": sum(item.startswith("reazonspeech:") for item in source_ids)}
    if len(sequences) != len(texts) or len(texts) < 20:
        raise RuntimeError("Training data is incomplete; expected at least 20 paired examples.")
    vocab_set = {token for text in texts for token in tokens(text)}
    vocabulary = [PAD, BLANK, UNK] + sorted(vocab_set)
    vocab_index = {token: i for i, token in enumerate(vocabulary)}
    targets = [[vocab_index[token] for token in tokens(text)] for text in texts]

    indices = list(range(len(texts)))
    random.shuffle(indices)
    validation_count = max(1, int(len(indices) * 0.1))
    validation_indices = indices[:validation_count]
    training_indices = indices[validation_count:]
    model = NASRBiGRUCTC(len(vocabulary), hidden=args.hidden)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-5)
    loss_fn = nn.CTCLoss(blank=1, reduction="mean", zero_infinity=True)
    best_validation = float("inf")
    best_state = None
    stale = 0
    history = []

    for epoch in range(args.epochs):
        model.train()
        random.shuffle(training_indices)
        total = 0.0
        used = 0
        for index in training_indices:
            seq = torch.from_numpy(sequences[index])
            target = torch.tensor(targets[index], dtype=torch.long)
            if seq.shape[0] < len(target) + sum(target[i] == target[i - 1] for i in range(1, len(target))):
                continue
            optimizer.zero_grad(set_to_none=True)
            log_probs = model(seq)
            loss = loss_fn(log_probs.unsqueeze(1), target, torch.tensor([seq.shape[0]]), torch.tensor([len(target)]))
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach())
            used += 1
        model.eval()
        val_total = 0.0
        val_used = 0
        with torch.no_grad():
            for index in validation_indices:
                seq = torch.from_numpy(sequences[index])
                target = torch.tensor(targets[index], dtype=torch.long)
                if seq.shape[0] < len(target) + sum(target[i] == target[i - 1] for i in range(1, len(target))):
                    continue
                lp = model(seq)
                val_loss = loss_fn(lp.unsqueeze(1), target, torch.tensor([seq.shape[0]]), torch.tensor([len(target)]))
                if torch.isfinite(val_loss):
                    val_total += float(val_loss)
                    val_used += 1
        metric = val_total / max(1, val_used)
        history.append({"epoch": epoch + 1, "train_loss": total / max(1, used),
                        "validation_loss": metric, "train_examples": used, "validation_examples": val_used})
        print(json.dumps(history[-1]))
        if metric < best_validation:
            best_validation = metric
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 4:
                break

    if best_state is None:
        raise RuntimeError("No valid checkpoint was produced.")
    model.load_state_dict(best_state)
    model.eval()
    errors = chars = 0
    with torch.no_grad():
        for index in validation_indices:
            prediction = greedy_decode(model(torch.from_numpy(sequences[index])), vocabulary)
            reference = texts[index]
            errors += edit_distance(prediction, reference)
            chars += len(reference)
    cer = errors / max(1, chars)

    result = {
        "kind": "nasr-ctc-bigru-v1",
        "inputSize": 40,
        "hiddenSize": args.hidden,
        "outputSize": len(vocabulary),
        "vocabulary": vocabulary,
        "blankId": 1,
        "fw": export_direction(model.fw),
        "bw": export_direction(model.bw),
        "why": model.why.detach().cpu().tolist(),
        "by": model.by.detach().cpu().tolist(),
        "featureVersion": 2,
        "tokenizerVersion": 1,
        "languageModel": build_lm([texts[i] for i in training_indices], vocabulary),
        "training": {
            "dataset": "mixed",
            "datasets": [
                {"name": "google/fleurs", "config": "ja_jp", "license": "CC-BY-4.0", "examples": source_counts["google/fleurs"]},
                {"name": "reazon-research/reazonspeech", "config": "tiny", "license": "CDLA-Sharing-1.0", "examples": source_counts["reazon-research/reazonspeech"], "use_restriction": "Japanese Copyright Act Article 30-4 only"}
            ],
            "examples": len(texts),
            "epochs_run": len(history),
            "best_validation_ctc_loss": best_validation,
            "greedy_validation_cer": cer,
            "validation_examples": len(validation_indices),
            "history": history,
            "pretrained_weights_used": False
        }
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({"model_path": str(output), "model_bytes": output.stat().st_size, "validation_cer": cer}, ensure_ascii=False))


if __name__ == "__main__":
    main()
