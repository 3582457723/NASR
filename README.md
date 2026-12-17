# NASR

**Nagippe Artificial Speech Recognition** — a local-first experimental speech-learning project.

## Current prototype

The first prototype is a phrase-classification baseline, not yet a general-purpose continuous speech-to-text engine.

- Captures microphone audio with `getUserMedia` and `MediaRecorder`.
- Uses Web Audio decoding and a custom radix-2 FFT with a Hann window and 20 mel-scale log-energy bands. Each recording becomes a time-ordered sequence of 40-value frames: normalized log-energy plus local temporal differences.
- Trains a small vanilla recurrent neural network (RNN) from user-labeled recordings using backpropagation through time and softmax cross-entropy.
- Stores recordings/features in IndexedDB and model weights in localStorage.
- Performs inference locally in the browser.

## Run

Serve this directory from **HTTPS** or **localhost**, then open `index.html`. Microphone access is normally blocked on insecure non-local origins.

No API keys, remote inference endpoints, pretrained models, Whisper, or Web Speech API are used.

## How to try it

1. Connect a microphone.
2. Record a short phrase and enter its exact transcript.
3. Add the sample to the local dataset.
4. Repeat with multiple distinct phrases. Record each phrase several times for better coverage.
5. Train the model, then record a new utterance and run inference.

## Limitations

This baseline classifies a complete recording into one of the phrases explicitly represented in its training set. It does **not** decode arbitrary sentences, perform phoneme/character alignment, or provide true streaming transcription. The displayed score is a relative class probability, not a calibrated accuracy estimate. The RNN processes frames in order and classifies a complete recording, but it still predicts only one known phrase per recording. It does not yet decode arbitrary text, use phoneme/character targets, or provide streaming transcription. Old vector-format samples remain visible in IndexedDB but are excluded from the new RNN training set; delete and re-record them to use them. More varied recordings and held-out evaluation are needed before drawing conclusions about recognition quality.

All learning data remains in the browser's local storage. Clearing site data removes it.
