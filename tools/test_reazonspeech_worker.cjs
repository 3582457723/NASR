const vm = require("node:vm");
const fs = require("node:fs");
const assert = require("node:assert/strict");
const code = fs.readFileSync("reazonspeech-worker.js","utf8");
function harness(decodeMillis = 12) {
  const messages=[], frames=[], inputs=[];
  let segments=[], active=[], start=0, position=0, clock=0, texts=[];
  const flush=()=>{if(active.length){
    const samples=new Float32Array(active.length*512);
    active.forEach((f,i)=>samples.set(f,i*512));
    segments.push({samples,start}); active=[];
  }};
  const context = {
    URL, Float32Array, Math,
    performance:{now:()=>clock},
    self:{location:{href:"https://example.com/NASR/reazonspeech-worker.js?v=2"}, postMessage:m=>messages.push(m)},
    OfflineRecognizer:class {
      constructor(config){
        assert.equal(config.modelConfig.modelType,"transducer");
        assert.equal(config.decodingMethod,"modified_beam_search");
        assert.equal(config.maxActivePaths,2);
        this.handle=1;
      }
      createStream(){ return {acceptWaveform(rate,samples){
        assert.equal(rate,16000); inputs.push(samples.slice());
        assert.ok(samples.slice(0,14400).every(x=>x===0));
        assert.ok(samples.slice(-14400).every(x=>x===0));
      },free(){}}; }
      decode(){clock+=decodeMillis;}
      getResult(){return {text:texts.shift() ?? "こんにちは"};}
    },
    createVad:(_,config)=>{
      assert.equal(config.sileroVad.minSilenceDuration,.27);
      return {handle:1,reset(){segments=[];active=[];position=0;},
        acceptWaveform(frame){frames.push(frame.slice());
          if(frame.some(v=>Math.abs(v)>.05)){
            if(!active.length) start=position;
            active.push(frame.slice());
          } else {flush();}
          position+=frame.length;
        },
        isDetected(){return active.length>0;},isEmpty(){return segments.length===0;},
        front(){return segments[0];},pop(){segments.shift();},flush};
    },
    importScripts:()=>{}
  };
  vm.createContext(context);
  vm.runInContext(code,context);
  vm.runInContext("Module.onRuntimeInitialized()", context);
  assert.equal(messages[0].type,"ready");
  function send(data){context.self.onmessage({data});}
  function begin(id=1){send({type:"begin",id});}
  function audio(samples,sampleRate=16000,id=1,queuedSeconds=0.08){
    send({type:"audio",id,sampleRate,samples,sentAt:Date.now(),queuedSeconds});
  }
  function end(id=1){send({type:"finish",id});}
  return {messages,frames,inputs,begin,audio,end,queueText:(...words)=>texts.push(...words)};
}
{
  const h=harness();
  h.begin();
  for(let i=0;i<4;i++)h.audio(new Float32Array(12000).fill(.25),48000);
  assert.equal(h.frames.length*512,15872);
  assert.ok(h.frames.every(frame=>frame.every(v=>Math.abs(v-.25)<1e-6)));
  h.end();
  assert.equal(h.frames.length*512,16384);
  assert.equal(h.inputs[0].length,16384+28800);
  assert.equal(h.messages.find(m=>m.type==="text").text,"こんにちは");
  assert.equal(h.messages.at(-1).type,"finished");
  assert.equal(h.messages.filter(m=>m.type==="ack").length,4);
}
{
  const h=harness(); h.begin(); h.queueText("こんにちは","ちは世界");
  // Continuous speech: force exactly one split, then finalize the remaining tail.
  for(let i=0;i<190;i++)h.audio(new Float32Array(512).fill(.25));
  h.end();
  const final=h.messages.filter(m=>m.type==="text");
  assert.equal(final.length,2);
  assert.equal(final[0].forced,true);
  assert.equal(final[1].forced,false);
  assert.equal(final[0].text,"こんにちは");
  assert.equal(final[1].text,"世界");
  assert.equal(h.inputs[1].length,(190-172)*512+5120+28800);
}
{
  const h=harness(); h.begin();
  h.audio(new Float32Array(1024).fill(.25)); h.audio(new Float32Array(512)); // seed RTF
  for(let i=0;i<65;i++)h.audio(new Float32Array(512).fill(.25));
  assert.equal(h.messages.filter(m=>m.type==="preview").length,1);
  h.end();
  assert.equal(h.messages.filter(m=>m.type==="text").length,2);
}
{
  const h=harness(6000); h.begin();
  h.audio(new Float32Array(1024).fill(.25)); h.audio(new Float32Array(512));
  for(let i=0;i<65;i++)h.audio(new Float32Array(512).fill(.25));
  assert.equal(h.messages.filter(m=>m.type==="preview").length,0);
  h.end();
}
{
  const h=harness(); h.begin();
  h.audio(new Float32Array(1024).fill(.25)); h.audio(new Float32Array(512));
  for(let i=0;i<65;i++)h.audio(new Float32Array(512).fill(.25),16000,1,2);
  assert.equal(h.messages.filter(m=>m.type==="preview").length,0);
  h.end();
}
console.log("RSR mocked worker: padding, 48 kHz resampling, 16 kHz fast path, forced boundary overlap, adaptive preview, queued/slow-device suppression, and finish passed.");
