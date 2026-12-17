const vm = require("node:vm");
const fs = require("node:fs");
const assert = require("node:assert/strict");
const messages=[], frames=[];
let segments=[], received=0;
const context = {
  URL, Float32Array, Math,
  self:{location:{href:"https://example.com/NASR/reazonspeech-worker.js"}, postMessage:m=>messages.push(m)},
  OfflineRecognizer:class {
    constructor(config){ assert.equal(config.modelConfig.modelType,"transducer"); this.handle=1; }
    createStream(){ return {acceptWaveform(rate,samples){ assert.equal(rate,16000); assert.ok(samples.length); },free(){}}; }
    decode(){}
    getResult(){return {text:"こんにちは"};}
  },
  createVad:()=>({handle:1,reset(){segments=[];},acceptWaveform(frame){frames.push(frame.slice());received+=frame.length;},isDetected(){return false;},isEmpty(){return segments.length===0;},front(){return segments[0];},pop(){segments.shift();},flush(){segments.push({samples:new Float32Array(512)});}}),
  importScripts:()=>{}
};
vm.createContext(context);
vm.runInContext(fs.readFileSync("reazonspeech-worker.js","utf8"), context);
vm.runInContext("Module.onRuntimeInitialized()",context);
assert.equal(messages[0].type,"ready");
context.self.onmessage({data:{type:"begin",id:1}});
for(let i=0;i<4;i++)context.self.onmessage({data:{type:"audio",id:1,sampleRate:48000,samples:new Float32Array(12000).fill(.25)}});
assert.equal(received,15872);
assert.ok(frames.every(frame=>frame.every(v=>Math.abs(v-.25)<1e-6)));
context.self.onmessage({data:{type:"finish",id:1}});
assert.equal(received,16384);
assert.equal(messages.find(m=>m.type==="text").text,"こんにちは");
assert.equal(messages.at(-1).type,"finished");
assert.equal(messages.filter(m=>m.type==="ack").length,4);
console.log("mock worker: continuous resampling, VAD frames, decoding, flush and acknowledgement passed");