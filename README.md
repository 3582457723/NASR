# NASR

**Nagippe Artificial Speech Recognition** — a local-first experimental speech-learning project.

## Current prototype

The first prototype is a phrase-classification baseline, not yet a general-purpose continuous speech-to-text engine.

- Captures microphone audio with `getUserMedia` and `MediaRecorder`.
- Uses Web Audio decoding and a hand-written spectral feature extractor (20 log-energy bands plus per-band variation).
- Trains a small feed-forward neural network from user-labeled recordings using backpropagation and softmax cross-entropy.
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

This baseline classifies a complete recording into one of the phrases explicitly represented in its training set. It does **not** decode arbitrary sentences, perform phoneme/character alignment, or provide true streaming transcription. The displayed score is a relative class probability, not a calibrated accuracy estimate. The feature extractor is intentionally simple and computationally expensive; this is a starting point for subsequent work on efficient framing, temporal modeling, phoneme/character decoding, and evaluation.

All learning data remains in the browser's local storage. Clearing site data removes it.
