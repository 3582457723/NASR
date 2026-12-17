# NASR

**Nagippe Artificial Speech Recognition** — a local-first experimental speech-learning project.

## Current prototype

The first prototype is a phrase-classification baseline, not yet a general-purpose continuous speech-to-text engine.

- Captures microphone audio with `getUserMedia` and `MediaRecorder`.
- Uses Web Audio decoding and a custom radix-2 FFT with a Hann window and 20 mel-scale log-energy bands; per-band mean and variation form a 40-value utterance feature vector.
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

This baseline classifies a complete recording into one of the phrases explicitly represented in its training set. It does **not** decode arbitrary sentences, perform phoneme/character alignment, or provide true streaming transcription. The displayed score is a relative class probability, not a calibrated accuracy estimate. The feature extractor summarizes each complete utterance and therefore discards much of its time ordering. The custom FFT improves computation, but temporal modeling, phoneme/character decoding, and evaluation are still future work.

All learning data remains in the browser's local storage. Clearing site data removes it.
