# RSR — ReazonSpeech

## 現行版

ツール名を NASR から **RSR** に変更しました。旧自作モデルの研究記録とリポジトリURLは維持します。

音声認識は **ReazonSpeech k2 v2 (日本語 Zipformer) + sherpa-onnx WebAssembly 1.12.35** に一時切り替えています。Silero VADで発話区間を検出し、話している途中から暫定字幕を繰り返し更新します。発話終了時または長い発話の区切りで字幕を確定します。Web Worker内で推論するため、UI操作と推論が分離されます。開始ボタンでモデルを読み込み、許可後にマイクを開始します。停止時に残りの字幕を確定し、マイクを解放します。

- 認識用のデータセット取得・モデル学習・APIキーは不要です。
- 音声はブラウザー内で処理し、外部送信・永続保存しません。
- 自己学習・録音の自動収集・話者分別はこの暫定版では停止しています。独自モデルのコードと学習ツールは保管しています。
- 初回は学習済みモデルとWASMの取得が必要です。上流の圧縮配布物は約144 MBで、展開後はさらに大きくなります。ブラウザーのメモリ・CPU次第で遅延が発生します。

### 認識精度・低遅延対策

- ReazonSpeech公式の前処理と同じ前後0.9秒の無音パディングを適用。
- 2候補の modified beam search で認識候補を比較（greedy-onlyから変更）。
- VADの無音待ちを0.45秒から0.27秒へ短縮し、連続発話は約5.5秒で強制区切り。区切り間の短い音声重複と文字境界の照合で文の分断を緩和。
- マイクバッファを1024サンプルに縮小し、16kHz入力は一括コピー。発話検出後約0.9秒から暫定字幕の認識を試み、以降は最低約0.65秒の新しい音声ごとに発話内容を再認識します。計測した推論時間に応じて間隔を自動調整し、処理待ちが増えた場合や確定直前は再推論を省略します。暫定字幕は同じ行を更新し、発話確定で置き換えます。
- 認識処理にかかった時間、処理待ちの秒数をUIに表示。実際の速度・文字誤り率は端末や環境で異なり、変更後の実モデル実測は未実施。
- 同じモデル配布物を再利用するので、モデルサイズやダウンロード量は増えません。

このエンジンは非ストリーミングモデルのため、マイク音声を逐次認識する専用モデルと同等の遅延は保証できません。

### 配置 (GitHub Pages)

リポジトリの Settings → Pages → Build and deployment → Source を **GitHub Actions** に設定し、Actions の **Deploy RSR with ReazonSpeech** を実行してください。以降は該当コードの main ブランチへの push で自動配置します。学習用ワークフローは既存の研究用として独立しています。モデルを Git にコミットしません。

### ローカル動作

Python 3.11以上と curl が必要です。リポジトリ直下で以下を実行し、ブラウザーで http://localhost:8000/ を開きます。

```sh
python tools/prepare_reazonspeech.py
python -m http.server 8000
```

使用する上流配布物・ライセンスは [NOTICE](tools/reazonspeech-NOTICE.txt) を参照してください。以前の自作エンジンは [research/legacy.html](research/legacy.html) と以下の研究記録に保存しています。

---

## 旧版の研究記録（現行UIには適用されません）

# NASR

**Nagippe Artificial Speech Recognition** — a local-first experimental speech-recognition research project.

## Current prototype (1.3.0)

- Captures microphone audio with `getUserMedia` and `MediaRecorder`.
- Uses Web Audio decoding and a custom radix-2 FFT with a Hann window and 20 mel-scale log-energy bands. Each recording becomes a sequence of 40-value frames (normalized log-energy plus local temporal differences).
- Tokenizes Japanese transcripts into Unicode grapheme clusters and builds a vocabulary from locally stored transcripts.
- Trains a custom bidirectional GRU encoder with independent forward and backward paths. Each path computes reset, update, and candidate gates; the two directional hidden states are concatenated before the CTC output layer.
- Implements CTC forward-backward loss in log space, posterior-derived gradients, recurrent backpropagation through time, gradient clipping, CTC prefix beam search, and Japanese character 2-gram language-model score fusion.
- Applies optional feature-domain SpecAugment during training: Gaussian feature noise, time masking, and feature-band masking. Augmentation is generated on the fly and never overwrites the original samples.
- Reports per-epoch training CTC loss and evaluates character error rate (CER) on a held-out subset when at least five compatible recordings are available.
- Uses validation CTC loss for best-checkpoint selection and early stopping when a held-out split is available; otherwise it falls back to training loss and reports that limitation in the UI.
- Reduces the learning rate by half on a plateau (floor: 0.00001), and restores the best recorded model weights instead of automatically keeping the final epoch.
- Stores audio features and labels in IndexedDB and model weights plus vocabulary in localStorage.
- Performs feature extraction, training, and inference locally in the browser.

## CTC sequence learning

Each training item consists of an acoustic feature sequence and a grapheme-token transcript. CTC learns the alignment internally; users do not need to mark character timestamps. The decoder collapses repeated adjacent token predictions and removes the blank token. The vocabulary reserves PAD, BLANK, and UNK IDs. The UI uses CTC prefix beam search with a configurable beam width (1–32). A locally trained character 2-gram model can add a weighted next-character log-probability to token-extension scores; set its weight to zero to disable it. Greedy decoding remains available in the engine as a baseline.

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

This is an early experimental recognizer, not a production-ready or general-purpose speech-to-text system. Recognition quality depends entirely on the user's own recorded dataset; a single sample is enough to start optimization but is not enough to expect useful generalization. The acoustic frontend is a compact log-mel approximation, not a full speech feature pipeline. The model is a small bidirectional GRU trained with plain SGD and CTC prefix beam search. The character 2-gram model is trained only from the user's transcripts and can be biased by a small dataset. SpecAugment operates on extracted features (not raw waveforms) and is not a substitute for diverse real-world recordings. There is no phoneme model, streaming transcription, or calibrated confidence. The validation subset is randomly sampled on each training run and is not a substitute for a carefully curated benchmark. Short recordings may fail the CTC minimum-frame constraint; record longer audio in that case. Existing phrase-classification weights are incompatible and are cleared on load. Old vector-format samples remain visible but are excluded from the current feature pipeline; delete and re-record them.

All learning data remains in the browser's local storage. Clearing site data removes it.


## 文字2-gram日本語言語モデル（0.7.0）
- 学習データの正解テキストから、文字単位の直前文字→次文字の頻度を集計する軽量な文字2-gram言語モデルを構築します。
- CTC Prefix Beam Search の文字追加候補に対し、言語モデルの対数確率を重み付きで加算するスコア融合を実装しました。
- UIの「日本語文字言語モデルの補正強度」で補正を調整できます。0は無効、初期値は0.25です。
- 登録済みテキストだけから学習するため、データが少ない場合は過学習・偏りが起こります。認識精度の向上を保証するものではありません。
- モデルと一緒にローカル保存され、外部通信は行いません。


## Feature-domain augmentation (0.8.0)

- Training can apply on-the-fly Gaussian noise to normalized acoustic features, contiguous time masking, and feature-band masking.
- The UI control **データ拡張強度** accepts 0–1; 0 disables augmentation. A modest value (for example 0.25) is a starting point, not a universally optimal setting.
- Augmentation is generated per training sample and epoch. The original IndexedDB feature sequences are not modified, and inference does not apply augmentation.
- This is a lightweight SpecAugment-inspired implementation, not a full waveform augmentation pipeline. Measure CER on held-out recordings before drawing conclusions about robustness.


## Evaluation engine (0.9.0)

- Implements Japanese grapheme-cluster Levenshtein distance and CER: character edit distance divided by the number of reference graphemes.
- When at least five compatible recordings exist, each training run randomly reserves approximately 20% as a held-out validation subset; the remaining samples are used for acoustic training and character 2-gram language-model construction.
- Validation decoding uses the configured CTC beam width and language-model weight. Validation sequences are not augmented.
- Shows first-to-final epoch mean training CTC loss and held-out CER, edit count, reference character count, sample count, and validation CTC loss when the target is representable.
- With fewer than five recordings, all compatible samples are used for training and the UI explicitly reports that held-out evaluation is unavailable.
- The split is randomized per run and is not stratified by speaker or phrase. For reliable comparisons, record a larger, varied dataset and maintain a fixed external test set.


## Training controls (1.0.0)

- **Early Stopping patience** controls how many consecutive epochs without a meaningful loss improvement are allowed before training stops. The improvement threshold is 0.001.
- **Learning-rate scheduler patience** controls how many non-improving epochs trigger a learning-rate reduction. The learning rate is halved, down to a floor of 0.00001.
- With a held-out validation subset, both best-checkpoint selection and early stopping use mean validation CTC loss. If no validation subset exists (fewer than five recordings), training loss is used instead; this can overfit and should not be interpreted as a generalization measure.
- The model restored and saved after training is the best checkpoint observed during the run, not necessarily the final epoch.
- Validation targets that cannot form a valid CTC alignment are skipped in the validation-loss average; CER evaluation remains a separate decoding-based measure.


## Bidirectional GRU acoustic model (1.2.0)

- Replaces the bidirectional vanilla RNN encoder with two independently parameterized GRU paths: forward and backward.
- Each GRU computes reset and update gates with sigmoid activations, a tanh candidate state, and the gated interpolation between candidate and previous hidden state.
- The two directional hidden states are concatenated at each acoustic frame and passed to the shared token projection and softmax layer before CTC decoding.
- Implements backpropagation through time for all three gate paths in both directions, including recurrent candidate, reset-gate, and update-gate gradients. Global gradient clipping includes both GRUs and the output projection.
- This remains a full-utterance bidirectional model: the backward path uses future frames, so it is not a streaming/zero-lookahead recognizer.
- Model format changed to `nasr-ctc-bigru-v1`. Existing BiRNN weights are intentionally cleared on load and must be retrained; locally stored recording features remain available.


## 1.3.0 — Local collection and experimental speaker clustering

- IndexedDB v2 preserves existing labeled samples and adds local `clips` and `speakers` stores.
- Microphone audio collection is opt-in and disabled by default. When enabled, recorded audio blobs and extracted features are stored locally. The UI can delete collected clips and speaker clusters.
- An experimental acoustic-feature clustering baseline assigns local speaker-cluster IDs per recording. It is not a trained speaker-verification model and does not establish a real person's identity.
- Optional pseudo-label generation requires an existing NASR model and uses a deliberately high, uncalibrated confidence threshold.
- Optional background retraining requires at least five manually labeled recordings and five pseudo-labeled clips. It is rate-limited and compares held-out CER before accepting a candidate model. A candidate that regresses is rejected.
- Current speaker clustering is per recording. It does not yet segment speaker changes within a single long recording or provide word-level timestamps.
- No external model or speech corpus is bundled or silently downloaded.

### Corpus licensing and selection

- ReazonSpeech is distributed under CDLA-Sharing-1.0; its dataset card restricts use to information analysis under Article 30-4 of Japan's Copyright Act.
- JSUT and JVS audio terms distinguish personal/non-commercial research from commercial use, which requires contacting the rights holders.
- Mozilla Common Voice's dataset terms prohibit attempting to determine speaker identities, so it is not suitable for training or evaluating speaker identification.
- NASR therefore requires an explicitly selected corpus and compatible permitted use before adding automatic corpus downloads or training-data import.


## Automatic model training policy

Manual model-training controls have been removed from the interface. When the local labeled dataset reaches five compatible recordings, NASR schedules background training automatically. Additional labeled recordings trigger another run when the dataset signature changes. Candidate models are evaluated against a held-out subset; when an existing model is available, a candidate with a materially worse held-out CER is rejected. No training starts until the minimum dataset size is reached.

This automates the training operation, not the creation of correct labels. The current from-scratch recognizer still needs an initial set of audio recordings paired with accurate transcripts before it can recognize speech. Unlabeled audio alone cannot provide reliable Japanese text labels from a randomly initialized model. Automatic corpus bootstrap remains a separate task and must respect the selected corpus license and permitted use.

## Japanese initial-model data preparation

NASR includes a reproducible preparation pipeline for the Japanese training split of
[Google FLEURS](https://huggingface.co/datasets/google/fleurs) (`ja_jp/train`). The
dataset is distributed under **CC BY 4.0**; retain attribution to the FLEURS dataset
authors and comply with the dataset card's attribution requirements when redistributing
derived artifacts.

- Workflow: `.github/workflows/prepare-fleurs.yml`
- Processor: `tools/prepare_fleurs.py`
- Trainer: `tools/train_initial_model.py` (custom PyTorch implementation of NASR's exact GRU gate equations; exports the same `nasr-ctc-bigru-v1` JSON weight layout used by the browser).
- Input: Japanese audio and `transcription` labels from the training split.
- Features: the same 20-band log-mel representation plus temporal deltas (40 values)
  used by the browser engine, at 16 kHz, 25 ms frames and 10 ms hop.
- Output: `nasr_fleurs_ja_train.npz` and `manifest.json` as a 14-day GitHub Actions
  artifact. The full split is selected when the workflow input `limit` is `0`.
- No pretrained recognition weights or remote inference are used.

The workflow then trains a fresh NASR BiGRU-CTC model from those features, uses a held-out
10% split, records greedy validation CER, and uploads the JSON model as a separate
14-day artifact. The model is still an experimental initial checkpoint: its measured CER
must be reviewed before it is embedded as the default browser model. Model-size measurement
and integration into `index.html` remain separate required steps.
