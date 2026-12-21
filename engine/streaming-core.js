/* RSR streaming engine v1 — causal log-mel + GRU + incremental CTC.
 * Browser and Node, no external inference libraries. Model weights are separate. */
(function(root) {
"use strict";
const RATE=16000, WINDOW=400, HOP=160, FFT=512, BANDS=40, STACK=2;
const KIND="rsr-causal-gru-ctc-v1", FEATURE="logmel40-stack2-v1";
const NEG=-Infinity;
const mel=hz=>2595*Math.log10(1+hz/700);
const hz=m=>700*(10**(m/2595)-1);
const points=Array.from({length:BANDS+2},(_,i)=>hz(mel(40)+(mel(8000)-mel(40))*i/(BANDS+1)));
const filters=Array.from({length:BANDS},(_,band)=>{
  const indices=[], weights=[], [a,b,c]=points.slice(band,band+3);
  for(let k=0;k<=FFT/2;k++){
    const f=k*RATE/FFT;
    if(f<a||f>c)continue;
    const weight=f<=b?(f-a)/(b-a):(c-f)/(c-b);
    if(weight>0){indices.push(k);weights.push(weight);}
  }
  return {indices,weights};
});
const windowFn=Float64Array.from({length:WINDOW},(_,i)=>.5-.5*Math.cos(2*Math.PI*i/(WINDOW-1)));
const reversed=new Uint16Array(FFT);
for(let i=0;i<FFT;i++){let x=i,r=0;for(let b=0;b<9;b++){r=(r<<1)|(x&1);x>>=1;}reversed[i]=r;}
const twiddleCos=Float64Array.from({length:FFT/2},(_,i)=>Math.cos(-2*Math.PI*i/FFT));
const twiddleSin=Float64Array.from({length:FFT/2},(_,i)=>Math.sin(-2*Math.PI*i/FFT));
function logAdd(a,b){if(a===NEG)return b;if(b===NEG)return a;const m=Math.max(a,b);return m+Math.log1p(Math.exp(Math.min(a,b)-m));}
function finiteArray(data,n,label){
  if(!Array.isArray(data)||data.length!==n||data.some(x=>!Number.isFinite(x)))throw Error("Invalid "+label);
  const out=Float32Array.from(data);if(out.some(x=>!Number.isFinite(x)))throw Error("Non-finite "+label);return out;
}
function tensor(obj,shape,label){
  const n=shape.reduce((a,b)=>a*b,1);
  if(!obj||!Array.isArray(obj.shape)||obj.shape.length!==shape.length||shape.some((x,i)=>obj.shape[i]!==x)||typeof obj.f32le!=="string"||obj.f32le.length!==4*Math.ceil(n*4/3))throw Error("Invalid tensor "+label);
  const raw=atob(obj.f32le);
  if(raw.length!==n*4)throw Error("Invalid byte length "+label);
  const bytes=Uint8Array.from(raw,c=>c.charCodeAt(0)), view=new DataView(bytes.buffer), out=new Float32Array(n);
  for(let i=0;i<n;i++){const x=view.getFloat32(i*4,true);if(!Number.isFinite(x))throw Error("Non-finite tensor "+label);out[i]=x;}
  return out;
}
function loadModel(raw){
  if(!raw||raw.kind!==KIND||raw.version!==1||raw.feature!==FEATURE||raw.sampleRate!==RATE||raw.blankId!==0)throw Error("Unsupported streaming model format");
  const vocabulary=raw.vocabulary;
  if(!Array.isArray(vocabulary)||vocabulary.length<2||vocabulary.length>8000||vocabulary[0]!=="<blank>"||vocabulary.some(x=>typeof x!=="string"||!x||x.length>32)||new Set(vocabulary).size!==vocabulary.length)throw Error("Invalid vocabulary");
  const hidden=raw.hiddenSizes;
  if(!Array.isArray(hidden)||hidden.length<1||hidden.length>4||hidden.some(x=>!Number.isInteger(x)||x<1||x>512))throw Error("Invalid GRU dimensions");
  const mean=finiteArray(raw.normalization?.mean,BANDS,"normalization mean"), std=finiteArray(raw.normalization?.std,BANDS,"normalization std");
  if(std.some(x=>x<1e-3))throw Error("Invalid normalization std");
  if(!Array.isArray(raw.layers)||raw.layers.length!==hidden.length)throw Error("Invalid GRU layers");
  const layers=hidden.map((h,i)=>{
    const d=i===0?BANDS*STACK:hidden[i-1], p=raw.layers[i];
    return {input:d,hidden:h,wi:tensor(p?.weight_ih,[3*h,d],"weight_ih "+i),wh:tensor(p?.weight_hh,[3*h,h],"weight_hh "+i),bi:tensor(p?.bias_ih,[3*h],"bias_ih "+i),bh:tensor(p?.bias_hh,[3*h],"bias_hh "+i)};
  });
  const last=hidden.at(-1), out=vocabulary.length;
  return {vocabulary:vocabulary.slice(),mean,std,layers,projection:tensor(raw.projection?.weight,[out,last],"projection"),bias:tensor(raw.projection?.bias,[out],"projection bias"),training:raw.training??null};
}
// Stateful area resampler: chunk boundaries become invisible to the feature extractor.
class Resampler{
  constructor(emit){this.emit=emit;this.rate=null;this.phase=0;this.sum=0;}
  push(samples,rate){
    if(!Number.isInteger(rate)||rate<8000||rate>192000)throw Error("Unsupported PCM sample rate");
    if(this.rate!==null&&this.rate!==rate)throw Error("Sample rate changed within a stream");
    this.rate=rate;
    if(rate===RATE&&this.phase===0){for(const value of samples)this.emit(Number.isFinite(value)?Math.max(-1,Math.min(1,value)):0);return;}
    const step=RATE/rate;
    for(const raw of samples){
      const value=Number.isFinite(raw)?Math.max(-1,Math.min(1,raw)):0;
      let left=step;
      while(left>1e-10){
        const n=Math.min(left,1-this.phase);this.sum+=value*n;this.phase+=n;left-=n;
        if(this.phase>=1-1e-10){this.emit(this.sum);this.phase=0;this.sum=0;}
      }
    }
  }
  finish(){if(this.phase>1e-10)this.emit(this.sum/this.phase);this.phase=0;this.sum=0;}
}
// Ring-buffer frontend: true causal 25 ms frames / 10 ms hop.
// Two adjacent frames are stacked, producing one 80-D feature every 20 ms.
class LogMel{
  constructor(mean,std,emit){
    this.mean=mean;this.std=std;this.emit=emit;
    this.ring=new Float32Array(WINDOW);this.re=new Float64Array(FFT);this.im=new Float64Array(FFT);
    this.power=new Float64Array(FFT/2+1);this.pos=0;this.samples=0;this.nextAt=WINDOW;this.first=null;this.frames=0;this.closed=false;
  }
  push(value){
    if(this.closed)throw Error("Frontend already finished");
    this.ring[this.pos]=value;this.pos=(this.pos+1)%WINDOW;this.samples++;
    if(this.samples===this.nextAt){this.extract();this.nextAt+=HOP;}
  }
  extract(){
    const {re,im,power}=this;re.fill(0);im.fill(0);
    for(let i=0;i<WINDOW;i++)re[reversed[i]]=this.ring[(this.pos+i)%WINDOW]*windowFn[i];
    for(let len=2;len<=FFT;len*=2){
      const half=len/2,step=FFT/len;
      for(let start=0;start<FFT;start+=len)for(let j=0;j<half;j++){
        const i=start+j,k=i+half,w=j*step,r=re[k]*twiddleCos[w]-im[k]*twiddleSin[w],m=re[k]*twiddleSin[w]+im[k]*twiddleCos[w];
        re[k]=re[i]-r;im[k]=im[i]-m;re[i]+=r;im[i]+=m;
      }
    }
    for(let k=0;k<power.length;k++)power[k]=(re[k]*re[k]+im[k]*im[k])/FFT;
    const feature=new Float32Array(BANDS);
    for(let b=0;b<BANDS;b++){const {indices,weights}=filters[b];let energy=1e-10;for(let j=0;j<indices.length;j++)energy+=power[indices[j]]*weights[j];
      const raw=Math.log(energy);
      feature[b]=this.mean?Math.max(-8,Math.min(8,(raw-this.mean[b])/this.std[b])):raw;
    }
    this.frames++;
    if(!this.first)this.first=feature;
    else{this.emitPair(this.first,feature);this.first=null;}
  }
  emitPair(a,b){const frame=new Float32Array(BANDS*STACK);frame.set(a);frame.set(b,BANDS);this.emit(frame);}
  finish(){
    if(this.closed)return;
    if(this.samples>0&&(this.frames===0||this.samples!==this.nextAt-HOP)){
      const target=this.nextAt;
      while(this.samples<target)this.push(0);
    }
    if(this.first){this.emitPair(this.first,this.first);this.first=null;}
    this.closed=true;
  }
}
function dot(matrix,offset,x){let sum=0;for(let j=0;j<x.length;j++)sum+=matrix[offset+j]*x[j];return sum;}
const sigmoid=x=>1/(1+Math.exp(-x));
// PyTorch-compatible GRU gate order: reset, update, candidate.
class CausalGRU{
  constructor(model){
    this.model=model;
    this.states=model.layers.map(l=>({h:new Float32Array(l.hidden),next:new Float32Array(l.hidden)}));
    this.logits=new Float32Array(model.vocabulary.length);
  }
  step(input){
    if(input.length!==BANDS*STACK)throw Error("Unexpected feature length");
    let x=input;
    for(let i=0;i<this.model.layers.length;i++){
      const l=this.model.layers[i], s=this.states[i], H=l.hidden, D=l.input;
      for(let j=0;j<H;j++){
        const r=sigmoid(dot(l.wi,j*D,x)+l.bi[j]+dot(l.wh,j*H,s.h)+l.bh[j]);
        const z=sigmoid(dot(l.wi,(H+j)*D,x)+l.bi[H+j]+dot(l.wh,(H+j)*H,s.h)+l.bh[H+j]);
        const n=Math.tanh(dot(l.wi,(2*H+j)*D,x)+l.bi[2*H+j]+r*(dot(l.wh,(2*H+j)*H,s.h)+l.bh[2*H+j]));
        s.next[j]=(1-z)*n+z*s.h[j];
      }
      [s.h,s.next]=[s.next,s.h];x=s.h;
    }
    for(let i=0;i<this.logits.length;i++)this.logits[i]=dot(this.model.projection,i*x.length,x)+this.model.bias[i];
    return this.logits;
  }
}
function topIndices(logits,k){
  const best=[];
  for(let i=1;i<logits.length;i++){
    let p=best.length;while(p>0&&logits[i]>logits[best[p-1]])p--;
    if(p<k){best.splice(p,0,i);if(best.length>k)best.pop();}
  }
  return best;
}
// Incremental log-domain CTC prefix beam search. A committed common prefix is
// removed from every beam; the last committed token is retained for CTC repeats.
class PrefixBeam{
  constructor(vocabulary,width=6,topK=12){
    if(!Number.isInteger(width)||width<1||width>32||!Number.isInteger(topK)||topK<1||topK>64)throw Error("Invalid beam parameters");
    this.vocab=vocabulary;this.width=width;this.topK=topK;this.stable=[];this.last=-1;this.beams=[{ids:[],pb:0,pn:NEG}];
  }
  step(logits){
    if(logits.length!==this.vocab.length)throw Error("CTC dimension mismatch");
    let max=NEG;for(const value of logits){if(!Number.isFinite(value))throw Error("Non-finite logits");max=Math.max(max,value);}
    let sum=0;for(const x of logits)sum+=Math.exp(x-max);const norm=max+Math.log(sum);
    const top=topIndices(logits,this.topK), map=new Map();
    function entry(ids){const key=ids.join(",");let e=map.get(key);if(!e){e={ids,pb:NEG,pn:NEG};map.set(key,e);}return e;}
    for(const b of this.beams){
      const total=logAdd(b.pb,b.pn), last=b.ids.length?b.ids.at(-1):this.last, same=entry(b.ids);
      same.pb=logAdd(same.pb,total+logits[0]-norm);
      const selected=last>0&&!top.includes(last)?[...top,last]:top;
      for(const c of selected){
        const lp=logits[c]-norm;
        if(c===last){
          same.pn=logAdd(same.pn,b.pn+lp);
          if(b.pb!==NEG){const e=entry([...b.ids,c]);e.pn=logAdd(e.pn,b.pb+lp);}
        }else{
          const e=entry([...b.ids,c]);e.pn=logAdd(e.pn,total+lp);
        }
      }
    }
    this.beams=[...map.values()].filter(b=>logAdd(b.pb,b.pn)!==NEG).sort((a,b)=>logAdd(b.pb,b.pn)-logAdd(a.pb,a.pn)).slice(0,this.width);
    const score=logAdd(this.beams[0].pb,this.beams[0].pn);
    for(const b of this.beams){b.pb-=score;b.pn-=score;}
    let n=0;
    while(this.beams.every(b=>b.ids.length>n&&b.ids[n]===this.beams[0].ids[n]))n++;
    if(n){const common=this.beams[0].ids.slice(0,n);this.stable.push(...common);this.last=common.at(-1);this.beams.forEach(b=>{b.ids=b.ids.slice(n);});}
  }
  text(ids){return ids.map(i=>this.vocab[i]==="<unk>"?"�":this.vocab[i]).join("");}
  result(){const stableText=this.text(this.stable),partialText=this.text(this.beams[0].ids);return {stableText,partialText,text:stableText+partialText};}
}
class StreamingEngine{
  constructor(raw,options={}){
    this.model=loadModel(raw);this.options=options;this.reset();
  }
  reset(){
    this.gru=new CausalGRU(this.model);this.decoder=new PrefixBeam(this.model.vocabulary,this.options.beamWidth??6,this.options.topK??12);
    this.featureFrames=0;this.closed=false;
    this.frontend=new LogMel(this.model.mean,this.model.std,x=>{this.decoder.step(this.gru.step(x));this.featureFrames++;});
    this.resampler=new Resampler(x=>this.frontend.push(x));
  }
  acceptPCM(samples,sampleRate=RATE){
    if(this.closed)throw Error("Stream finished; call reset first");
    if(!ArrayBuffer.isView(samples)||samples instanceof DataView)throw Error("PCM must be a typed array");
    this.resampler.push(samples,sampleRate);return this.result();
  }
  result(){return {...this.decoder.result(),featureFrames:this.featureFrames,final:this.closed};}
  finish(){if(!this.closed){this.resampler.finish();this.frontend.finish();this.closed=true;}return this.result();}
}
const api={KIND,FEATURE,RATE,WINDOW,HOP,FFT,BANDS,STACK,Resampler,LogMel,loadModel,CausalGRU,PrefixBeam,StreamingEngine};
if(typeof module==="object"&&module.exports)module.exports=api;
else root.RSRStreaming=api;
})(globalThis);
