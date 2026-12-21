/* RSR: ReazonSpeech k2 v2 / sherpa-onnx 1.12.35, local WebAssembly. */
"use strict";
const assetRoot = new URL("./vendor/reazonspeech/", self.location.href);
let vad, recognizer, ready = false, session = null, failed = false;
const RATE = 16000, FRAME = 512;
const PAD = Math.round(RATE * .9); // ReazonSpeech's official transcribe() uses 0.9 s on both ends.
const HARD_LIMIT = Math.ceil(5.5 * RATE / FRAME);
const FIRST_PREVIEW = Math.ceil(.9 * RATE / FRAME);
const MIN_PREVIEW_INTERVAL = .65; // seconds of new audio between provisional decodes
const PREVIEW_MARGIN = .25; // avoid a redundant preview immediately before a forced final
const PRE_ROLL = Math.ceil(.45 * RATE / FRAME);
const OVERLAP = Math.round(.32 * RATE);
let averageRtf = null;
function send(type, fields = {}) { self.postMessage({type, ...fields}); }
function fail(error) {
  if (failed) return;
  failed = true;
  send("error", {message: String(error?.message || error)});
}
var Module = {
  locateFile: name => new URL(name, assetRoot).href,
  setStatus: status => { if (status) send("progress", {status}); },
  onAbort: reason => fail("WebAssembly: " + reason),
  onRuntimeInitialized() {
    try {
      recognizer = new OfflineRecognizer({
        featConfig: {sampleRate: RATE, featureDim: 80},
        modelConfig: {
          transducer: {encoder: "./transducer-encoder.onnx", decoder: "./transducer-decoder.onnx", joiner: "./transducer-joiner.onnx"},
          modelType: "transducer", tokens: "./tokens.txt", numThreads: 1, provider: "cpu", debug: 0
        },
        // Two hypotheses rather than greedy-only search: bound the decoder overhead.
        decodingMethod: "modified_beam_search", maxActivePaths: 2
      }, Module);
      vad = createVad(Module, {
        sileroVad: {model: "./silero_vad.onnx", threshold: .50, minSilenceDuration: .27, minSpeechDuration: .18, maxSpeechDuration: 6, windowSize: FRAME},
        sampleRate: RATE, numThreads: 1, provider: "cpu", debug: 0, bufferSizeInSeconds: 30
      });
      if (!recognizer.handle || !vad.handle) throw new Error("認識モデルを初期化できませんでした");
      ready = true;
      send("ready");
    } catch (error) { fail(error); }
  }
};
function padded(samples, preceding = null) {
  const n = preceding?.length || 0;
  const input = new Float32Array(PAD + n + samples.length + PAD);
  if (n) input.set(preceding, PAD);
  input.set(samples, PAD + n);
  return input;
}
function decode(samples, preceding = null) {
  const input = padded(samples, preceding);
  const start = performance.now();
  const stream = recognizer.createStream();
  try {
    stream.acceptWaveform(RATE, input);
    recognizer.decode(stream);
    const text = String(recognizer.getResult(stream).text || "").trim();
    const ms = performance.now() - start;
    const rtf = ms / 1000 / (input.length / RATE);
    averageRtf = averageRtf === null ? rtf : averageRtf * .7 + rtf * .3;
    return {text, ms, rtf};
  } finally { stream.free(); }
}
// Remove only a matching boundary, and only after a forced split.
function trimOverlap(previous, next) {
  const a = Array.from(previous), b = Array.from(next);
  for (let n = Math.min(12, a.length, b.length); n >= 2; n--) {
    if (a.slice(-n).join("") === b.slice(0,n).join("")) return b.slice(n).join("");
  }
  return next;
}
function isNeighboring(tail, start) {
  return Boolean(tail && Number.isFinite(start) && Math.abs(start - tail.end) < RATE * .45);
}
function resetPreview() {
  session.previewFrames = [];
  session.nextPreviewAt = FIRST_PREVIEW;
  session.lastPreviewText = "";
  session.speechFrames = 0;
}
function decodeSegments(forced = false) {
  let count = 0;
  while (!vad.isEmpty()) {
    const segment = vad.front();
    vad.pop();
    if (!segment.samples.length) continue;
    const tail = session.tail;
    const neighboring = isNeighboring(tail, segment.start);
    const result = decode(segment.samples, neighboring ? tail.audio : null);
    if (neighboring) result.text = trimOverlap(tail.text, result.text);
    send("text", {id: session.id, text: result.text, ms: result.ms, rtf: result.rtf,
      audioSeconds: segment.samples.length / RATE, forced});
    session.tail = forced && result.text && Number.isFinite(segment.start) ?
      {audio: segment.samples.slice(-OVERLAP), text: result.text, end: segment.start + segment.samples.length} : null;
    count++;
  }
  if (count) resetPreview();
  return count;
}
function mergeFrames(frames) {
  const joined = new Float32Array(frames.length * FRAME);
  frames.forEach((f, i) => joined.set(f, i * FRAME));
  return joined;
}
function speechState(detecting) {
  if (detecting === session.detecting) return;
  session.detecting = detecting;
  send("speech", {id: session.id, detecting});
}
function maybePreview() {
  if (session.speechFrames < session.nextPreviewAt || session.finishing) return;
  // Never enqueue extra recognition work behind microphone audio.
  if (session.lag > 250 || session.queuedSeconds > .8) return;
  const duration = session.previewFrames.length * FRAME / RATE;
  const tail = session.tail;
  const neighboring = isNeighboring(tail, session.previewStart);
  const overlapSeconds = neighboring ? tail.audio.length / RATE : 0;
  const inputSeconds = duration + 1.8 + overlapSeconds;
  // Try an early preview even before the first final result has provided a speed estimate.
  const estimatedSeconds = averageRtf === null ? .35 : averageRtf * inputSeconds;
  const remaining = (HARD_LIMIT - session.speechFrames) * FRAME / RATE;
  if (estimatedSeconds + PREVIEW_MARGIN >= remaining) return;
  const result = decode(mergeFrames(session.previewFrames), neighboring ? tail.audio : null);
  if (neighboring) result.text = trimOverlap(tail.text, result.text);
  // Each preview supersedes the previous one; never append it to the final transcript.
  if (result.text !== session.lastPreviewText && (result.text || session.lastPreviewText)) {
    session.lastPreviewText = result.text;
    send("preview", {id: session.id, text: result.text, ms: result.ms, audioSeconds: duration});
  }
  // Slow hardware gradually lengthens its interval instead of repeatedly decoding the same prefix.
  const measured = Math.max(result.ms / 1000, averageRtf * (inputSeconds + MIN_PREVIEW_INTERVAL));
  const interval = Math.max(MIN_PREVIEW_INTERVAL, measured * 1.9);
  session.nextPreviewAt = session.speechFrames + Math.ceil(interval * RATE / FRAME);
}
function processFrame() {
  session.processedSamples += FRAME;
  vad.acceptWaveform(session.frame);
  session.used = 0;
  const finalized = decodeSegments() > 0;
  const detecting = vad.isDetected();
  if (detecting && (!session.detecting || finalized)) {
    resetPreview();
    session.previewFrames = session.preRoll.slice();
    session.previewStart = session.processedSamples - (session.previewFrames.length + 1) * FRAME;
  }
  if (detecting) {
    session.speechFrames++;
    // Keep the complete current utterance, including the short pre-roll, so the
    // model can revise earlier words as the surrounding context becomes available.
    session.previewFrames.push(session.frame.slice());
    if (session.speechFrames >= HARD_LIMIT) {
      vad.flush();
      decodeSegments(true);
      resetPreview();
      session.preRoll = [];
      speechState(false);
      return;
    }
    maybePreview();
  } else {
    resetPreview();
  }
  speechState(detecting);
  session.preRoll.push(session.frame.slice());
  if (session.preRoll.length > PRE_ROLL) session.preRoll.shift();
}
function pushSample(value) {
  session.frame[session.used++] = value;
  if (session.used === FRAME) processFrame();
}
function acceptAudio(samples, sampleRate) {
  if (!Number.isFinite(sampleRate) || sampleRate < RATE) throw new Error("対応していないマイクのサンプルレート: " + sampleRate);
  if (sampleRate === RATE && session.phase === 0) {
    // The usual 16 kHz path uses bulk typed-array copies, avoiding JS loops for each sample.
    let offset = 0;
    while (offset < samples.length) {
      const n = Math.min(FRAME - session.used, samples.length - offset);
      session.frame.set(samples.subarray(offset, offset + n), session.used);
      session.used += n;
      offset += n;
      if (session.used === FRAME) processFrame();
    }
    return;
  }
  const step = RATE / sampleRate;
  for (const sample of samples) {
    let remaining = step;
    while (remaining > 1e-9) {
      const portion = Math.min(remaining, 1 - session.phase);
      session.sum += sample * portion;
      session.phase += portion;
      remaining -= portion;
      if (session.phase >= 1 - 1e-9) {
        pushSample(session.sum);
        session.phase = 0; session.sum = 0;
      }
    }
  }
}
self.onmessage = ({data}) => {
  if (!ready || failed) return;
  try {
    if (data.type === "begin") {
      vad.reset();
      session = {id: data.id, frame: new Float32Array(FRAME), used: 0, phase: 0, sum: 0, detecting: false,
        speechFrames: 0, processedSamples: 0, preRoll: [], previewFrames: [], previewStart: 0,
        nextPreviewAt: FIRST_PREVIEW, lastPreviewText: "", finishing: false, tail: null, lag: Infinity, queuedSeconds: Infinity};
      send("begun", {id: data.id});
    } else if (session && session.id === data.id && data.type === "audio") {
      session.lag = Number.isFinite(data.sentAt) ? Math.max(0, Date.now() - data.sentAt) : Infinity;
      session.queuedSeconds = Number.isFinite(data.queuedSeconds) ? data.queuedSeconds : Infinity;
      acceptAudio(data.samples, data.sampleRate);
      send("ack", {id: data.id, seconds: data.samples.length / data.sampleRate});
    } else if (session && session.id === data.id && data.type === "finish") {
      session.finishing = true;
      session.lag = Infinity; // no speculative work while finishing
      if (session.phase > 1e-9) pushSample(session.sum / session.phase);
      if (session.used) {
        session.frame.fill(0, session.used);
        processFrame();
      }
      vad.flush();
      decodeSegments();
      vad.reset();
      session = null;
      send("finished", {id: data.id});
    }
  } catch (error) { fail(error); }
};
try {
  importScripts(new URL("sherpa-onnx-asr.js", assetRoot).href,
                new URL("sherpa-onnx-vad.js", assetRoot).href,
                new URL("sherpa-onnx-wasm-main-vad-asr.js", assetRoot).href);
} catch (error) { fail(error); }
