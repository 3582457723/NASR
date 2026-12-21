const vm = require("node:vm");
const fs = require("node:fs");
const assert = require("node:assert/strict");
class Element {
  constructor() {
    this.dataset = {}; this.children = []; this.value = ""; this.events = {};
    this.classList = {toggle() {}}; this.disabled = false; this.parent = null;
    this.scrollHeight = 0; this.scrollTop = 0;
  }
  set textContent(value) {
    this.value = String(value);
    this.children.forEach(child => { child.parent = null; });
    this.children = [];
  }
  get textContent() { return this.value + this.children.map(c => c.textContent).join(""); }
  append(child) { this.children.push(child); child.parent = this; }
  remove() {
    if (this.parent) this.parent.children = this.parent.children.filter(c => c !== this);
    this.parent = null;
  }
  setAttribute() {}
  addEventListener(name,fn) { this.events[name] = fn; }
  click() { this.events.click(); }
}
function makeNode() { return {connect(){},disconnect(){},gain:{value:1}}; }
const elements = new Map();
const doc = {getElementById(id) {
  if (!elements.has(id)) elements.set(id,new Element());
  return elements.get(id);
},createElement(){return new Element();}};
let latestWorker, stopped = false;
class Worker {
  constructor() { latestWorker = this; this.sent = []; }
  postMessage(message) { this.sent.push(message); }
  terminate() {}
  receive(data) { this.onmessage({data}); }
}
class AudioContext {
  constructor() { this.sampleRate = 16000; this.state = "running"; this.destination=makeNode(); }
  async resume() {}
  async close() {}
  createMediaStreamSource() { return makeNode(); }
  createScriptProcessor() { return makeNode(); }
  createGain() { return makeNode(); }
}
const track = {addEventListener(){},stop(){stopped = true;}};
const media = {getTracks:()=>[track],getAudioTracks:()=>[track]};
const context = {document:doc,Worker,URL,location:{href:"https://example.com/RSR/"},
  navigator:{mediaDevices:{getUserMedia:async()=>media}},
  window:{AudioContext,addEventListener(){}},setTimeout:()=>1,clearTimeout:()=>{}};
vm.createContext(context);
vm.runInContext(fs.readFileSync("reazonspeech-live.js","utf8"), context);
(async () => {
  const start = doc.getElementById("liveStart"), stop = doc.getElementById("liveStop"), log = doc.getElementById("liveTranscript");
  start.click(); latestWorker.receive({type:"ready"});
  await new Promise(resolve=>setImmediate(resolve));
  const id = latestWorker.sent.find(m=>m.type==="begin").id;
  const send = (type,text) => latestWorker.receive({type,id,text,ms:12});
  send("preview","おは");
  assert.equal(log.children.length,1);
  const provisional = log.children[0];
  send("preview","おはよう");
  assert.equal(log.children.length,1);
  assert.equal(log.children[0],provisional,"replace text on the same live row");
  assert.equal(log.textContent,"おはよう");
  send("preview","");
  assert.equal(log.children.length,0,"withdraw an empty revised hypothesis");
  send("preview","おはようございます");
  send("text","おはようございます。");
  assert.equal(log.children.length,1);
  assert.equal(log.textContent,"おはようございます。");
  send("preview","本日");
  assert.equal(log.children.length,2);
  stop.click();
  assert.equal(stopped,true);
  assert.equal(log.children.length,2,"leave provisional caption visible while finalizing");
  send("preview","無視"); // late previews during stopping are ignored
  assert.equal(log.textContent,"おはようございます。本日");
  send("text","本日もよろしくお願いします。");
  send("finished");
  assert.equal(log.children.length,2);
  assert.equal(log.textContent,"おはようございます。本日もよろしくお願いします。");
  assert.equal(start.disabled,false);
  assert.equal(stop.disabled,true);
  console.log("RSR mocked UI: live row revisions, provisional withdrawal, finalization, and stop passed.");
})().catch(error=>{console.error(error);process.exitCode=1;});
