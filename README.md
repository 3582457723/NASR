# NASR

**Nagippe Artificial Speech Recognition** — a local-first experimental speech-recognition research project.

## Current prototype (0.6.0)

- Captures microphone audio with `getUserMedia` and `MediaRecorder`.
- Uses Web Audio decoding and a custom radix-2 FFT with a Hann window and 20 mel-scale log-energy bands. Each recording becomes a sequence of 40-value frames (normalized log-energy plus local temporal differences).
- Tokenizes Japanese transcripts into Unicode grapheme clusters and builds a vocabulary from locally stored transcripts.
- Trains a small unidirectional vanilla RNN to emit a token distribution at every acoustic frame.
- Implements CTC forward-backward loss in log space, posterior-derived gradients, recurrent backpropagation through time, gradient clipping, and greedy CTC decoding.
- Stores audio features and labels in IndexedDB and model weights plus vocabulary in localStorage.
- Performs feature extraction, training, and inference locally in the browser.

## CTC sequence learning

Each training item consists of an acoustic feature sequence and a grapheme-token transcript. CTC learns the alignment internally; users do not need to mark character timestamps. The decoder collapses repeated adjacent token predictions and removes the blank token. The vocabulary reserves PAD, BLANK, and UNK IDs. The UI uses CTC prefix beam search with a configurable beam width (1–32). Greedy decoding remains available in the engine as a baseline. Language-model rescoring is not implemented.

## Run

Serve this directory from **HTTPS** or **localhost**, then open `index.html`. Microphone access is normally blocked on insecure non-local origins.

No API keys, remote inference endpoints, pretrained models, Whisper, or Web Speech API are used.

## How to try it

1. Connect a microphone.
2. Record a short utterance and enter its exact transcript.
3. Add the sample to the local dataset.
4. Repeat with varied utterances, including different pronunciations and recording conditions.
5. Train the CTC model, then record an utterance and run inference.

## Limitations

This is an early experimental recognizer, not a production-ready or general-purpose speech-to-text system. Recognition quality depends entirely on the user's own recorded dataset; a single sample is enough to start optimization but is not enough to expect useful generalization. The acoustic frontend is a compact log-mel approximation, not a full speech feature pipeline. The model is a small unidirectional RNN trained with plain SGD and CTC prefix beam search. There is no language model, phoneme model, streaming transcription, noise-robust augmentation, validation split, or calibrated confidence. Short recordings may fail the CTC minimum-frame constraint; record longer audio in that case. Existing phrase-classification weights are incompatible and are cleared on load. Old vector-format samples remain visible but are excluded from the current feature pipeline; delete and re-record them.

All learning data remains in the browser's local storage. Clearing site data removes it.


## 文字2-gram日本語言語モデル（0.7.0）
- 学習データの正解テキストから、文字単位の直前文字→次文字の頻度を集計する軽量な文字2-gram言語モデルを構築します。
- CTC Prefix Beam Search の文字追加候補に対し、言語モデルの対数確率を重み付きで加算するスコア融合を実装しました。
- UIの「日本語文字言語モデルの補正強度」で補正を調整できます。0は無効、初期値は0.25です。
- 登録済みテキストだけから学習するため、データが少ない場合は過学習・偏りが起こります。認識精度の向上を保証するものではありません。
- モデルと一緒にローカル保存され、外部通信は行いません。
