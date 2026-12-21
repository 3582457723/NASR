# RSR streaming engine — phase 1

RSR 独自の因果的ストリーミング音声認識エンジンです。既存の ReazonSpeech を短い音声区間ごとに再実行する方式とは独立しています。

## 現在の状態

- エンジン本体、モデルローダー、音声入力・特徴抽出、GRU 推論、CTC 増分デコーダー、Web Worker インターフェース、学習・エクスポート用スクリプトを実装。
- 実際の日本語学習済み重みは未作成です。テストの人工重みは動作検証に限り、本番には配布しません。
- 現行の index.html は ReazonSpeech を使い続けます。未学習モデルを選択したり、認識結果を偽造したりしません。

## アーキテクチャ

```text
PCM (マイク)
  → 状態保持型サンプルレート変換 (16 kHz)
  → 25 ms 窓 / 10 ms ホップ、40次元 log-mel
  → 隣接2フレームの結合 (80次元、約20 ms間隔)
  → 単方向GRU（標準128ユニット×2層、学習時に変更可）
  → 文字クラス投影
  → 増分CTC prefix beam search
  → 確定候補 + 修正可能な暫定文字列
```

RNNの隠れ状態とCTCのビームは音声チャンク間で保持されます。後から到着した音声を使って既に処理した特徴量を再計算しません。特徴抽出は未来フレームによる発話全体の正規化を使わず、学習データから得た固定の平均・標準偏差を使用します。約20 msは特徴量の更新間隔であり、実際の文字認識遅延を保証する値ではありません。

CTCの共通接頭辞は保持し、暫定候補だけを更新できます。ビーム探索による近似なので誤認識しないことを保証するものではありません。

## ファイル

| ファイル | 内容 |
|---|---|
| streaming-core.js | ブラウザー/Node共用の推論コア（外部ライブラリ不要） |
| streaming-worker.js | Workerメッセージによる非同期推論 |
| ../tools/streaming_features.py | 同一仕様のPython特徴抽出 |
| ../tools/train_streaming_model.py | 新規の因果的GRU-CTC学習とモデル出力 |
| ../tools/test_streaming_engine.cjs | 分割不変性、GRUゲート、CTC探索、Workerプロトコルのテスト |
| ../tools/test_streaming_features.py | PythonとJavaScriptの数値照合 |

## モデル仕様 (v1)

`kind: rsr-causal-gru-ctc-v1`、`version: 1`、`feature: logmel40-stack2-v1`。語彙のID 0は `<blank>`、学習器ではID 1を `<unk>` とします。特徴の平均・標準偏差、各GRU層の重み・バイアス、出力投影を格納します。テンソルは形状とリトルエンディアンfloat32のBase64表現で、読込時に形状・サイズ・有限性を検証します。旧BiGRUモデルや旧特徴量データは互換ではありません。

## 学習準備（開発工程）

Python 3.11以上、NumPy、PyTorchが必要です。利用許諾を確認した日本語音声を16-bit PCM WAVに変換し、別の録音に対して train/validation を明示したJSONLを用意します。話者や録音内容も分離することを推奨します。

```json
{"audio":"train/001.wav","text":"こんにちは","split":"train"}
{"audio":"validation/001.wav","text":"おはようございます","split":"validation"}
```

上記は形式例です。実際の学習には多様な話者・音声・文章を含む十分な件数が必要です。

リポジトリ直下で実行:

```sh
python tools/train_streaming_model.py --manifest path/to/manifest.jsonl
```

出力は `engine/models/rsr-stream-v1.json`。訓練データだけで正規化統計と語彙を計算し、独立した検証データのgreedy CER・空出力率を記録します。最良の検証CERの重みを保存しますが、一定精度を満たす保証はなく、本番に自動採用しません。学習は開発者向けで、通常の文字起こしUIに学習操作は追加しません。

## Workerインターフェース

同じオリジンから `engine/streaming-worker.js` をロードします。実モデルが配置されている場合に限り準備完了になります。メッセージ: begin / audio（Float32Array PCM・sampleRate） / finish。返信: progress / ready / begun / preview（text・stableText・partialText・featureFrames） / ack / text / finished / error。現段階では連続セッションを処理し、最後に確定します。発話区間検出、話者分離、音声による精度評価は次の段階です。

## テスト

```sh
node tools/test_streaming_engine.cjs
python tools/test_streaming_features.py
```

テストは開発用人工重みと数値的な信号を使用します。実音声認識の精度評価ではありません。学習器はPyTorchを必要とするため、PyTorchがない環境では構文検査のみ可能です。
