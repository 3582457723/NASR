const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const {KIND,FEATURE,RATE,BANDS,Resampler,LogMel,loadModel,CausalGRU,PrefixBeam,StreamingEngine} = require("../engine/streaming-core.js");
function tensor(shape, values){
  const n=shape.reduce((a,b)=>a*b,1), bytes=Buffer.alloc(n*4);
  for(let i=0;i<n;i++)bytes.writeFloatLE(values ? values(i) : 0,i*4);
  return {shape,f32le:bytes.toString("base64")};
}
function fixture(){
  const layer=(d,h)=>({weight_ih:tensor([3*h,d],i=>Math.sin(i*.13)*.01),weight_hh:tensor([3*h,h],i=>Math.cos(i*.2)*.04),bias_ih:tensor([3*h],i=>i*.015),bias_hh:tensor([3*h])});
  return {kind:KIND,version:1,feature:FEATURE,sampleRate:RATE,blankId:0,vocabulary:["<blank>","あ","い"],hiddenSizes:[3,2],
    normalization:{mean:Array(BANDS).fill(-10),std:Array(BANDS).fill(2)},
    layers:[layer(80,3),layer(3,2)],projection:{weight:tensor([3,2],i=>Math.sin(i)*.05),bias:tensor([3],i=>i===1?5:-2)}};
}
function waveform(rate,length){
  return Float32Array.from({length},(_,i)=>.21*Math.sin(i*2*Math.PI*440/rate)+.09*Math.cos(i*2*Math.PI*1230/rate));
}
function chunks(x,sizes,fn){
  let p=0,i=0;
  while(p<x.length){const n=sizes[i++%sizes.length];fn(x.subarray(p,p+n));p+=n;}
}
function rawFeatures(x,rate,sizes){
  const out=[], fe=new LogMel(null,null,f=>out.push(Array.from(f))), rs=new Resampler(v=>fe.push(v));
  chunks(x,sizes,s=>rs.push(s,rate));rs.finish();fe.finish();return out;
}
if(process.argv.includes("--dump-features")){
  const cases=[[16000,240],[16000,400],[16000,560],[44100,9135],[48000,10003],[8000,811],[16000,1600],[16000,0]];
  fs.writeFileSync(1,JSON.stringify(cases.map(([rate,length])=>({rate,waveform:Array.from(waveform(rate,length)),features:rawFeatures(waveform(rate,length),rate,[1,73,1024,17])}))));
  process.exit(0);
}
{
  const x=waveform(44100,8123);
  assert.deepEqual(rawFeatures(x,44100,[x.length]),rawFeatures(x,44100,[1,11,512,79]));
  const z=rawFeatures(new Float32Array(240),16000,[240]);
  assert.equal(z.length,1);assert.equal(z[0].length,80);
  assert.equal(rawFeatures(new Float32Array(0),16000,[1]).length,0);
}
{
  const model=fixture(), a=new StreamingEngine(model), b=new StreamingEngine(model), x=waveform(48000,96000);
  a.acceptPCM(x,48000);
  let prev=0;
  chunks(x,[13,479,1024,327],part=>{const s=b.acceptPCM(part,48000);assert.ok(s.featureFrames>=prev);prev=s.featureFrames;});
  assert.deepEqual(a.finish(),b.finish());
  assert.equal(a.featureFrames,100);
  for(let i=0;i<a.gru.states.length;i++)assert.deepEqual(a.gru.states[i].h,b.gru.states[i].h);
  assert.throws(()=>b.acceptPCM(x,48000),/finished/);
  b.reset();b.acceptPCM(x,48000);assert.deepEqual(b.finish(),a.finish());
}
{
  const m=fixture();m.hiddenSizes=[1];
  m.layers=[{weight_ih:tensor([3,80]),weight_hh:tensor([3,1],i=>i===2?.4:0),
    bias_ih:tensor([3],i=>i===2?.7:0),bias_hh:tensor([3],i=>i===2?.2:0)}];
  m.projection={weight:tensor([3,1],i=>i===1?1:0),bias:tensor([3])};
  const gru=new CausalGRU(loadModel(m));let h=0;
  for(let i=0;i<4;i++){h=.5*Math.tanh(.7+.5*(.4*h+.2))+.5*h;const logits=gru.step(new Float32Array(80));assert.ok(Math.abs(logits[1]-h)<1e-6);}
  m.layers[0].bias_ih.shape=[99];assert.throws(()=>loadModel(m),/Invalid tensor/);
}
{
  const vocab=["<blank>","あ","い"], decoder=new PrefixBeam(vocab,32,3);
  const frames=[[0,3,1],[2,2,0],[0,3,1],[1,0,3]];
  const exact=new Map();
  function visit(t,path,p){
    if(t===frames.length){let prev=-1,txt="";for(const id of path){if(id&&id!==prev)txt+=vocab[id];prev=id;}exact.set(txt,(exact.get(txt)||0)+p);return;}
    const probs=frames[t].map(Math.exp),z=probs.reduce((a,b)=>a+b,0);
    for(let i=0;i<3;i++)visit(t+1,[...path,i],p*probs[i]/z);
  }
  visit(0,[],1);
  for(const frame of frames)decoder.step(frame);
  assert.equal(decoder.result().text,[...exact].sort((a,b)=>b[1]-a[1])[0][0]);
  const repeated=new PrefixBeam(vocab,1,2);
  repeated.step([-10,10,-10]);repeated.step([-10,10,-10]);
  assert.equal(repeated.result().text,"あ");
  repeated.step([10,-10,-10]);repeated.step([-10,10,-10]);
  assert.equal(repeated.result().text,"ああ");
}
(async()=>{
  const messages=[], model=fixture();
  const ctx={URL,atob,Float32Array,performance,fetch:async()=>({ok:true,json:async()=>model}),
    self:{location:{href:"https://example.com/engine/streaming-worker.js"},postMessage:m=>messages.push(m)},
    importScripts(){vm.runInContext(fs.readFileSync("engine/streaming-core.js","utf8"),ctx);}};
  vm.createContext(ctx);
  vm.runInContext(fs.readFileSync("engine/streaming-worker.js","utf8"),ctx);
  await new Promise(resolve=>setImmediate(resolve));
  assert.ok(messages.some(m=>m.type==="ready"));
  const send=data=>ctx.self.onmessage({data});
  send({type:"begin",id:10});
  send({type:"audio",id:10,samples:waveform(16000,1600),sampleRate:16000});
  assert.ok(messages.some(m=>m.type==="preview"&&m.id===10&&m.text==="あ"),"live recognition is emitted before finish");
  send({type:"audio",id:10,samples:waveform(16000,1600),sampleRate:16000});
  send({type:"finish",id:10});
  assert.equal(messages.at(-1).type,"finished");
  assert.equal(messages.filter(m=>m.type==="ack").length,2);
  assert.equal(messages.filter(m=>m.type==="text").length,1);
  assert.equal(messages.find(m=>m.type==="text").text,"あ");
  assert.equal(messages.find(m=>m.type==="text").featureFrames,10);
  console.log("RSR causal engine: feature/chunk invariance, stateful GRU, exact CTC path comparison, repeated CTC tokens, invalid model rejection, worker partial/final protocol passed.");
})().catch(e=>{console.error(e);process.exitCode=1;});
