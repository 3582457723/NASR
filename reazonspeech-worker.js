/* NASR: ReazonSpeech k2 v2 / sherpa-onnx 1.12.35, local WebAssembly. */
"use strict";
const assetRoot = new URL("./vendor/reazonspeech/", self.location.href);
let vad, recognizer, ready = false, session = null, failed = false;
const RATE = 16000, FRAME = 512;
function send(type, fields = {}) { self.postMessage({type, ...fields}); }
function fail(error) {
  if (failed) return;
  failed = true;
  send("error", {message: String(error?.message || error)});
}
// The upstream runtime is a classic Emscripten script, not an ES module.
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
        decodingMethod: "greedy_search"
      }, Module);
      vad = createVad(Module, {
        sileroVad: {model: "./silero_vad.onnx", threshold: 0.50, minSilenceDuration: .45, minSpeechDuration: .25, maxSpeechDuration: 8, windowSize: FRAME},
        sampleRate: RATE, numThreads: 1, provider: "cpu", debug: 0, bufferSizeInSeconds: 30
      });
      if (!recognizer.handle || !vad.handle) throw new Error("認識モデルを初期化できませんでした");
      ready = true;
      send("ready");
    } catch (error) { fail(error); }
  }
};
function decodeSegments() {
  while (!vad.isEmpty()) {
    const segment = vad.front();
    vad.pop();
    if (!segment.samples.length) continue;
    const stream = recognizer.createStream();
    try {
      stream.acceptWaveform(RATE, segment.samples);
      recognizer.decode(stream);
      const text = String(recognizer.getResult(stream).text || "").trim();
      if (text) send("text", {id: session.id, text});
    } finally { stream.free(); }
  }
}
function pushSample(value) {
  session.frame[session.used++] = value;
  if (session.used === FRAME) {
    vad.acceptWaveform(session.frame);
    session.used = 0;
    decodeSegments();
    const detecting = vad.isDetected();
    if (detecting !== session.detecting) {
      session.detecting = detecting;
      send("speech", {id: session.id, detecting});
    }
  }
}
// Area averaging keeps the rate conversion continuous across microphone buffers.
function acceptAudio(samples, sampleRate) {
  if (!Number.isFinite(sampleRate) || sampleRate < RATE) throw new Error("対応していないマイクのサンプルレート: " + sampleRate);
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
      session = {id: data.id, frame: new Float32Array(FRAME), used: 0, phase: 0, sum: 0, detecting: false};
      send("begun", {id: data.id});
    } else if (session && session.id === data.id && data.type === "audio") {
      acceptAudio(data.samples, data.sampleRate);
      send("ack", {id: data.id, seconds: data.samples.length / data.sampleRate});
    } else if (session && session.id === data.id && data.type === "finish") {
      if (session.phase > 1e-9) pushSample(session.sum / session.phase);
      if (session.used) {
        session.frame.fill(0, session.used);
        vad.acceptWaveform(session.frame);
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
