/* Experimental worker for the independent RSR streaming engine.
 * No model or network ASR API is bundled. */
"use strict";
importScripts("./streaming-core.js");
let engine=null, session=null, lastText="", loading=true;
const send=(type,fields={})=>self.postMessage({type,...fields});
function fail(error){send("error",{message:error?.message||String(error)});}
(async()=>{
  try{
    const url=new URL("./models/rsr-stream-v1.json",self.location.href);
    send("progress",{status:"RSR streaming model loading"});
    const response=await fetch(url);
    if(!response.ok)throw Error("独自ストリーミングモデルが配置されていません ("+response.status+")");
    engine=new RSRStreaming.StreamingEngine(await response.json());
    loading=false;send("ready");
  }catch(error){loading=false;fail(error);}
})();
self.onmessage=({data})=>{
  if(loading||!engine)return;
  try{
    if(data.type==="begin"){
      engine.reset();session=data.id;lastText="";send("begun",{id:session});
    }else if(session!==null&&data.id===session&&data.type==="audio"){
      const start=performance.now();
      const result=engine.acceptPCM(data.samples,data.sampleRate);
      if(result.text!==lastText){
        lastText=result.text;
        send("preview",{id:session,...result,ms:performance.now()-start});
      }
      send("ack",{id:session,seconds:data.samples.length/data.sampleRate});
    }else if(session!==null&&data.id===session&&data.type==="finish"){
      const start=performance.now(), result=engine.finish();
      send("text",{id:session,...result,ms:performance.now()-start});
      send("finished",{id:session});session=null;
    }
  }catch(error){fail(error);}
};
