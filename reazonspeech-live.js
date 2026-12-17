/* NASR realtime transcription UI. Actual inference runs off the UI thread. */
"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const startButton = $("liveStart"), stopButton = $("liveStop"), transcript = $("liveTranscript");
  let worker = null, ready = false, state = "idle", id = 0, session = null, timeout = null;
  let context = null, media = null, source = null, processor = null, muted = null, pending = 0;
  const defaultMessage = "ReazonSpeech · 初回は学習済みモデルの取得が必要です";
  function status(text, detail, active = false) {
    $("liveState").textContent = text;
    $("liveState").classList.toggle("active", active);
    $("liveModel").textContent = detail;
    startButton.disabled = state !== "idle";
    stopButton.disabled = state === "idle" || state === "stopping";
  }
  function mic(active) {
    $("micDot").classList.toggle("on", active);
    $("micStatus").textContent = active ? "マイク接続済み" : "マイク未接続";
  }
  function releaseMic() {
    if (processor) { processor.onaudioprocess = null; processor.disconnect(); }
    if (source) source.disconnect();
    if (muted) muted.disconnect();
    if (media) media.getTracks().forEach(track => track.stop());
    if (context) context.close().catch(() => {});
    processor = source = muted = media = context = null;
    mic(false);
  }
  function removeWorker() {
    if (worker) worker.terminate();
    worker = null; ready = false;
  }
  function finishIdle(detail) {
    clearTimeout(timeout); timeout = null;
    state = "idle"; session = null; pending = 0;
    status("停止中", detail);
  }
  function fail(message) {
    releaseMic(); removeWorker();
    finishIdle("エラー: " + message);
    $("liveState").textContent = "開始・処理エラー";
    if (!transcript.dataset.hasText) transcript.textContent = "文字起こしできませんでした。モデルの配置・通信・マイクの許可をご確認ください。";
  }
  function launchWorker() {
    if (worker) return;
    worker = new Worker(new URL("./reazonspeech-worker.js", location.href));
    const current = worker;
    worker.onerror = e => { if (current === worker) fail(e.message || "認識エンジンの読み込みに失敗しました"); };
    worker.onmessage = ({data}) => {
      if (current !== worker) return;
      if (data.type === "error") { fail(data.message); return; }
      if (data.type === "progress" && state === "loading") {
        let detail = data.status;
        const match = detail.match(/(\d+)\/(\d+)/);
        if (match && Number(match[2])) detail = "モデル取得中 " + Math.min(100, Number(match[1]) / Number(match[2]) * 100).toFixed(1) + "%";
        else if (/running/i.test(detail)) detail = "モデルを初期化中…";
        status("モデル準備中", detail);
      }
      if (data.type === "ready") {
        ready = true; clearTimeout(timeout);
        if (state === "loading") openMic(session);
        return;
      }
      if (data.id !== session) return;
      if (data.type === "ack") pending = Math.max(0, pending - data.seconds);
      if (data.type === "speech" && state === "recording") {
        status(data.detecting ? "音声認識中" : "聞き取り中", "ReazonSpeech · ローカル推論", true);
      }
      if (data.type === "text") {
        if (!transcript.dataset.hasText) transcript.textContent = "";
        transcript.dataset.hasText = "1";
        const line = document.createElement("div");
        line.textContent = data.text;
        transcript.append(line);
        transcript.scrollTop = transcript.scrollHeight;
      }
      if (data.type === "finished" && state === "stopping") {
        if (!transcript.dataset.hasText) transcript.textContent = "音声を認識できませんでした。";
        finishIdle("ReazonSpeech · モデル準備完了");
      }
    };
  }
  async function openMic(run) {
    if (run !== session) return;
    state = "connecting";
    status("マイク接続中", "ブラウザーのマイク許可を確認してください");
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("HTTPSまたはlocalhostから開いてください");
      const stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,noiseSuppression:true},video:false});
      if (run !== session) { stream.getTracks().forEach(track => track.stop()); return; }
      media = stream;
      const Audio = window.AudioContext || window.webkitAudioContext;
      if (!Audio) throw new Error("Web Audio API非対応");
      try { context = new Audio({sampleRate:16000}); } catch (_) { context = new Audio(); }
      await context.resume();
      if (run !== session) return;
      if (context.state !== "running") throw new Error("AudioContextを開始できませんでした");
      source = context.createMediaStreamSource(media);
      processor = context.createScriptProcessor(4096, 1, 1);
      muted = context.createGain(); muted.gain.value = 0;
      worker.postMessage({type:"begin", id:run});
      processor.onaudioprocess = event => {
        event.outputBuffer.getChannelData(0).fill(0);
        if (state !== "recording" || run !== session) return;
        const samples = new Float32Array(event.inputBuffer.getChannelData(0));
        const sampleRate = context.sampleRate;
        pending += samples.length / sampleRate;
        if (pending > 30) { fail("処理が音声入力に追いつきません。端末の負荷を下げて再開してください。"); return; }
        worker.postMessage({type:"audio", id:run, sampleRate, samples}, [samples.buffer]);
      };
      for (const track of media.getAudioTracks()) {
        track.addEventListener("ended", () => { if (run === session && state === "recording") stop(); }, {once:true});
      }
      source.connect(processor); processor.connect(muted); muted.connect(context.destination);
      state = "recording"; mic(true);
      status("聞き取り中", "ReazonSpeech · ローカル推論", true);
      transcript.textContent = "聞き取り中…";
    } catch (error) { if (run === session) fail(error.message || String(error)); }
  }
  function start() {
    if (state !== "idle") return;
    session = ++id; pending = 0;
    transcript.textContent = "モデル準備中…";
    delete transcript.dataset.hasText;
    state = "loading";
    status("モデル準備中", "ReazonSpeechの学習済みモデルを読み込んでいます");
    if (ready) { openMic(session); return; }
    try {
      launchWorker();
      if (!ready) timeout = setTimeout(() => fail("モデルの読み込みが10分で完了しませんでした"), 600000);
    } catch (error) { fail(error.message); }
  }
  function stop() {
    if (state === "idle" || state === "stopping") return;
    if (state !== "recording") {
      releaseMic(); if (!ready) removeWorker();
      transcript.textContent = "文字起こしをキャンセルしました。";
      finishIdle(ready ? "ReazonSpeech · モデル準備完了" : defaultMessage);
      return;
    }
    state = "stopping"; releaseMic();
    status("字幕を確定中", "残りの音声を処理しています");
    worker.postMessage({type:"finish", id:session});
    timeout = setTimeout(() => fail("残りの字幕の確定がタイムアウトしました"), 120000);
  }
  startButton.addEventListener("click", start);
  stopButton.addEventListener("click", stop);
  window.addEventListener("pagehide", () => { releaseMic(); removeWorker(); finishIdle(defaultMessage); });
  status("待機中", defaultMessage);
})();
