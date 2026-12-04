import {useEffect,useRef,useState,type DragEvent} from 'react';
import './media-capture.css';

export type CaptureKind='photo'|'video'|'audio';

const BUTTON:Record<CaptureKind,string>={photo:'Camera',video:'Record video',audio:'Record audio'};
const TITLE:Record<CaptureKind,string>={photo:'Take a photo',video:'Record a video',audio:'Record audio'};

const stamp=()=>new Date().toISOString().slice(0,19).replace(/[-:]/g,'').replace('T','-');
const clock=(seconds:number)=>`${Math.floor(seconds/60)}:${String(Math.floor(seconds%60)).padStart(2,'0')}`;

function deviceError(error:unknown,kind:CaptureKind){
  const name=(error as {name?:string})?.name||'';
  const device=kind==='audio'?'microphone':'camera';
  if(name==='NotAllowedError'||name==='SecurityError')return `Access to the ${device} is blocked. Allow it in the browser's site settings, then try again.`;
  if(name==='NotFoundError'||name==='OverconstrainedError')return `No ${device} was found.`;
  if(name==='NotReadableError')return `The ${device} is in use by another app.`;
  return `Could not open the ${device}.`;
}

/** Recorded audio as 16-bit PCM WAV, a type every audio input of the app accepts. */
async function toWav(blob:Blob){
  const context=new AudioContext();
  try{
    const audio=await context.decodeAudioData(await blob.arrayBuffer());
    const channels=Math.min(2,audio.numberOfChannels),frames=audio.length,rate=audio.sampleRate;
    const data=new DataView(new ArrayBuffer(44+frames*channels*2));
    const text=(at:number,value:string)=>{for(let i=0;i<value.length;i++)data.setUint8(at+i,value.charCodeAt(i));};
    text(0,'RIFF');data.setUint32(4,36+frames*channels*2,true);text(8,'WAVE');text(12,'fmt ');
    data.setUint32(16,16,true);data.setUint16(20,1,true);data.setUint16(22,channels,true);data.setUint32(24,rate,true);
    data.setUint32(28,rate*channels*2,true);data.setUint16(32,channels*2,true);data.setUint16(34,16,true);text(36,'data');data.setUint32(40,frames*channels*2,true);
    const tracks=Array.from({length:channels},(_,c)=>audio.getChannelData(c));
    let at=44;
    for(let i=0;i<frames;i++)for(let c=0;c<channels;c++){const s=Math.max(-1,Math.min(1,tracks[c][i]));data.setInt16(at,s<0?s*0x8000:s*0x7fff,true);at+=2;}
    return new Blob([data],{type:'audio/wav'});
  }finally{void context.close();}
}

function recorderType(kind:CaptureKind){
  const types=kind==='video'?['video/mp4;codecs=avc1,mp4a','video/mp4','video/webm;codecs=vp9,opus','video/webm']:['audio/webm;codecs=opus','audio/webm','audio/mp4'];
  return types.find(type=>typeof MediaRecorder!=='undefined'&&MediaRecorder.isTypeSupported(type))||'';
}

/** Opens the computer's camera or microphone and hands back what was captured as a file. */
export function CaptureButton({kind,onFile,disabled=false,className='text-button',label}:{kind:CaptureKind;onFile:(file:File)=>void;disabled?:boolean;className?:string;label?:string}){
  const [open,setOpen]=useState(false);
  const supported=typeof navigator!=='undefined'&&!!navigator.mediaDevices?.getUserMedia;
  if(!supported)return null;
  return <>
    <button type="button" className={`${className} capture-button`} disabled={disabled} onClick={()=>setOpen(true)}>{label||BUTTON[kind]}</button>
    {open?<CaptureDialog kind={kind} onClose={()=>setOpen(false)} onFile={file=>{setOpen(false);onFile(file);}}/>:null}
  </>;
}

function CaptureDialog({kind,onClose,onFile}:{kind:CaptureKind;onClose:()=>void;onFile:(file:File)=>void}){
  const dialog=useRef<HTMLDialogElement>(null),live=useRef<HTMLVideoElement>(null);
  const stream=useRef<MediaStream|null>(null),recorder=useRef<MediaRecorder|null>(null),chunks=useRef<Blob[]>([]);
  const [devices,setDevices]=useState<MediaDeviceInfo[]>([]),[deviceId,setDeviceId]=useState('');
  const [error,setError]=useState(''),[starting,setStarting]=useState(true),[recording,setRecording]=useState(false),[seconds,setSeconds]=useState(0);
  const [level,setLevel]=useState(0),[taken,setTaken]=useState<File|null>(null),[url,setUrl]=useState(''),[saving,setSaving]=useState(false);

  useEffect(()=>{dialog.current?.showModal();return()=>stopStream();},[]);
  useEffect(()=>{if(!taken)void start(deviceId);},[deviceId,taken]);
  useEffect(()=>()=>{if(url)URL.revokeObjectURL(url);},[url]);
  useEffect(()=>{if(!recording)return;const begun=Date.now();const timer=window.setInterval(()=>setSeconds((Date.now()-begun)/1000),250);return()=>clearInterval(timer);},[recording]);

  function stopStream(){
    if(recorder.current&&recorder.current.state!=='inactive'){recorder.current.ondataavailable=null;recorder.current.onstop=null;recorder.current.stop();}
    recorder.current=null;
    stream.current?.getTracks().forEach(track=>track.stop());stream.current=null;
  }

  async function start(id:string){
    stopStream();setStarting(true);setError('');
    const pick=id?{deviceId:{exact:id}}:true;
    try{
      const media=await navigator.mediaDevices.getUserMedia(kind==='audio'?{audio:pick}:{video:id?{deviceId:{exact:id},width:{ideal:1920},height:{ideal:1080}}:{width:{ideal:1920},height:{ideal:1080}},audio:kind==='video'});
      stream.current=media;
      if(live.current){live.current.srcObject=media;void live.current.play().catch(()=>{});}
      const all=await navigator.mediaDevices.enumerateDevices();
      setDevices(all.filter(d=>d.kind===(kind==='audio'?'audioinput':'videoinput')));
      if(kind!=='photo')watchLevel(media);
    }catch(e){setError(deviceError(e,kind));}
    finally{setStarting(false);}
  }

  function watchLevel(media:MediaStream){
    if(!media.getAudioTracks().length)return;
    const context=new AudioContext(),analyser=context.createAnalyser();analyser.fftSize=512;
    context.createMediaStreamSource(media).connect(analyser);
    const samples=new Uint8Array(analyser.fftSize);
    const tick=()=>{if(stream.current!==media){void context.close();return;}analyser.getByteTimeDomainData(samples);let peak=0;for(const s of samples)peak=Math.max(peak,Math.abs(s-128));setLevel(Math.min(1,peak/90));requestAnimationFrame(tick);};
    requestAnimationFrame(tick);
  }

  function show(file:File){stopStream();setTaken(file);setUrl(URL.createObjectURL(file));}

  function takePhoto(){
    const video=live.current;if(!video||!video.videoWidth)return;
    const canvas=document.createElement('canvas');canvas.width=video.videoWidth;canvas.height=video.videoHeight;
    canvas.getContext('2d')!.drawImage(video,0,0);
    canvas.toBlob(blob=>{if(blob)show(new File([blob],`camera-${stamp()}.jpg`,{type:'image/jpeg'}));},'image/jpeg',.95);
  }

  function startRecording(){
    if(!stream.current)return;
    const type=recorderType(kind);
    let next:MediaRecorder;
    try{next=new MediaRecorder(stream.current,type?{mimeType:type}:undefined);}catch{setError('This browser cannot record here.');return;}
    chunks.current=[];
    next.ondataavailable=event=>{if(event.data.size)chunks.current.push(event.data);};
    next.onstop=async()=>{
      const blob=new Blob(chunks.current,{type:next.mimeType||type});
      if(!blob.size){setError('Nothing was recorded. Try again.');return;}
      if(kind==='audio'){
        setSaving(true);
        try{show(new File([await toWav(blob)],`recording-${stamp()}.wav`,{type:'audio/wav'}));}
        catch{setError('Could not read the recording. Try again.');}
        finally{setSaving(false);}
      }else show(new File([blob],`camera-${stamp()}.${(next.mimeType||type).includes('mp4')?'mp4':'webm'}`,{type:blob.type}));
    };
    recorder.current=next;next.start(1000);setSeconds(0);setRecording(true);
  }

  function stopRecording(){const current=recorder.current;recorder.current=null;setRecording(false);if(current&&current.state!=='inactive')current.stop();}

  function retake(){setTaken(null);setUrl('');setSeconds(0);}
  function close(){stopStream();onClose();}

  const devicePick=!taken&&devices.length>1?<select className="capture-device" aria-label={kind==='audio'?'Microphone':'Camera'} value={deviceId} disabled={recording} onChange={e=>setDeviceId(e.target.value)}>
    <option value="">{kind==='audio'?'Default microphone':'Default camera'}</option>
    {devices.map((d,i)=><option key={d.deviceId||i} value={d.deviceId}>{d.label||`${kind==='audio'?'Microphone':'Camera'} ${i+1}`}</option>)}
  </select>:null;

  return <dialog ref={dialog} className="capture-dialog" onCancel={e=>{e.preventDefault();e.stopPropagation();close();}} onClick={e=>{if(e.target===dialog.current&&!recording)close();}}>
    <button type="button" className="dialog-close icon-button" aria-label="Close" onClick={close}><span className="vs-glyph" aria-hidden="true">×</span></button>
    <h2>{TITLE[kind]}</h2>
    <div className={`capture-stage capture-${kind}`}>
      {taken?(kind==='photo'?<img src={url} alt="Captured photo"/>:kind==='video'?<video src={url} controls playsInline/>:<audio src={url} controls/>)
        :kind==='audio'?<div className="capture-meter" aria-hidden="true"><span style={{transform:`scaleX(${level})`}}/></div>
        :<video ref={live} className="capture-live" muted playsInline autoPlay/>}
      {!taken&&starting&&!error?<span className="capture-status">{kind==='audio'?'Opening the microphone…':'Opening the camera…'}</span>:null}
      {recording?<span className="capture-recording" role="status">{clock(seconds)}</span>:null}
    </div>
    {error?<div className="message error" role="alert">{error}</div>:null}
    <div className="capture-actions">
      {devicePick}
      {taken?<><button type="button" className="button secondary" onClick={retake}>{kind==='photo'?'Retake':'Record again'}</button><button type="button" className="button primary" onClick={()=>onFile(taken)}>Use this</button></>
        :kind==='photo'?<button type="button" className="button primary" disabled={starting||!!error} onClick={takePhoto}>Take photo</button>
        :recording?<button type="button" className="button primary" onClick={stopRecording}>Stop</button>
        :<button type="button" className="button primary" disabled={starting||!!error||saving} onClick={startRecording}>{saving?'Saving…':'Start recording'}</button>}
    </div>
  </dialog>;
}

/** Drag and drop for an input area; `dragging` marks the area while a file is over it. */
export function useFileDrop(onFiles:(files:File[])=>void,disabled=false){
  const [dragging,setDragging]=useState(false);
  const depth=useRef(0);
  const over=(event:DragEvent)=>{if(!Array.from(event.dataTransfer.types).includes('Files'))return;event.preventDefault();event.dataTransfer.dropEffect=disabled?'none':'copy';};
  return {dragging:dragging&&!disabled,bind:{
    onDragOver:over,
    onDragEnter:(event:DragEvent)=>{over(event);if(Array.from(event.dataTransfer.types).includes('Files')){depth.current++;setDragging(true);}},
    onDragLeave:()=>{depth.current=Math.max(0,depth.current-1);if(!depth.current)setDragging(false);},
    onDrop:(event:DragEvent)=>{event.preventDefault();depth.current=0;setDragging(false);const files=Array.from(event.dataTransfer.files);if(!disabled&&files.length)onFiles(files);},
  }};
}
