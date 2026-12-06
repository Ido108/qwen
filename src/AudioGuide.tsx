import {useEffect,useId,useRef,useState,type PointerEvent as ReactPointerEvent} from 'react';
import type {Api} from './ModelSettings';
import {FilePicker} from './FilePicker';
import {CaptureButton,useFileDrop} from './MediaCapture';

/** The whole uploaded file and the section of it that the video uses; end null means to the end of the file. */
type Section={source:string;start:number;end:number|null};
type Peaks={duration:number|null;start:number;end:number;peaks:number[]};
const exact=(seconds:number)=>Math.round(seconds*100)/100;
const MIN_PART=0.1;
/** 0:12.25 */
export const clock=(seconds:number)=>{const minutes=Math.floor(seconds/60);return `${minutes}:${(seconds-minutes*60).toFixed(2).padStart(5,'0')}`;};

/** The waveform of the file (or of the zoomed stretch): drag to choose the part, drag its edges or its middle, tap to move the playhead. */
function Waveform({api,source,length,from,to,start,end,cursor,disabled,onSelect,onSeek,onDuration,onDragging}:{api:Api;source:string;length:number|null;from:number;to:number;start:number;end:number;cursor:number;disabled:boolean;onSelect:(start:number,end:number)=>void;onSeek:(seconds:number)=>void;onDuration:(seconds:number)=>void;onDragging:(dragging:boolean)=>void}){
  const box=useRef<HTMLDivElement>(null),canvas=useRef<HTMLCanvasElement>(null);
  const [width,setWidth]=useState(0),[peaks,setPeaks]=useState<Peaks|null>(null),[failed,setFailed]=useState(false);
  const drag=useRef<{mode:'start'|'end'|'move'|'new';anchor:number;start:number;end:number;x:number;moved:boolean}|null>(null);
  const whole=length!=null&&start<=0&&end>=length-0.01;
  useEffect(()=>{const element=box.current;if(!element)return;const observer=new ResizeObserver(([entry])=>setWidth(Math.round(entry.contentRect.width)));observer.observe(element);return()=>observer.disconnect();},[]);
  useEffect(()=>{
    if(!width)return;
    let alive=true;
    const buckets=Math.max(50,Math.min(4000,Math.round(width)));
    const range=length!=null&&(from>0||to<length-0.01)?`&start=${from.toFixed(3)}&end=${to.toFixed(3)}`:'';
    const timer=window.setTimeout(()=>api(`/api/audio-uploads/${source}/peaks?buckets=${buckets}${range}`)
      .then((data:Peaks)=>{if(!alive)return;setPeaks(data);setFailed(false);if(data.duration)onDuration(data.duration);})
      .catch(()=>{if(alive)setFailed(true);}),120);
    return()=>{alive=false;clearTimeout(timer);};
  // eslint-disable-next-line react-hooks/exhaustive-deps
  },[api,source,width,from,to,length]);
  useEffect(()=>{
    const element=canvas.current;if(!element||!width)return;
    const ratio=window.devicePixelRatio||1,height=84;
    element.width=Math.round(width*ratio);element.height=Math.round(height*ratio);
    const context=element.getContext('2d');if(!context)return;
    context.setTransform(ratio,0,0,ratio,0,0);context.clearRect(0,0,width,height);
    const span=Math.max(0.001,to-from),x=(seconds:number)=>(seconds-from)/span*width;
    const selectedFrom=x(start),selectedTo=x(end);
    if(!whole){context.fillStyle='rgba(98,70,219,0.10)';context.fillRect(selectedFrom,0,selectedTo-selectedFrom,height);}
    const values=peaks&&Math.abs(peaks.start-from)<0.01&&Math.abs(peaks.end-to)<0.01?peaks.peaks:peaks?.peaks||[];
    const loudest=Math.max(0.02,...values);
    for(let column=0;column<width;column+=3){
      const value=values.length?values[Math.min(values.length-1,Math.floor(column/width*values.length))]/loudest:0;
      const bar=Math.max(1,value*(height-10));
      context.fillStyle=whole||(column>=selectedFrom&&column<=selectedTo)?'#6246db':'#c3bed6';
      context.fillRect(column,(height-bar)/2,2,bar);
    }
    if(!whole){
      context.fillStyle='#6246db';
      for(const edge of [selectedFrom,selectedTo]){context.fillRect(edge-1,0,2,height);context.fillRect(edge-4,0,8,12);context.fillRect(edge-4,height-12,8,12);}
    }
    if(cursor>=from&&cursor<=to){context.fillStyle='#171a30';context.fillRect(x(cursor)-0.75,0,1.5,height);}
  },[peaks,width,from,to,start,end,cursor,whole]);
  function secondsAt(clientX:number){const rect=box.current!.getBoundingClientRect();const value=from+(clientX-rect.left)/rect.width*(to-from);return Math.max(0,Math.min(length??to,value));}
  function down(event:ReactPointerEvent<HTMLDivElement>){
    if(disabled||length==null)return;
    try{event.currentTarget.setPointerCapture(event.pointerId);}catch{/* the drag still works inside the waveform */}
    const rect=event.currentTarget.getBoundingClientRect(),px=event.clientX-rect.left,span=to-from;
    const edgeFrom=(start-from)/span*rect.width,edgeTo=(end-from)/span*rect.width,near=event.pointerType==='touch'?18:10;
    const mode=Math.abs(px-edgeFrom)<=near&&Math.abs(px-edgeFrom)<=Math.abs(px-edgeTo)?'start':Math.abs(px-edgeTo)<=near?'end':!whole&&px>edgeFrom&&px<edgeTo?'move':'new';
    drag.current={mode,anchor:secondsAt(event.clientX),start,end,x:event.clientX,moved:false};
  }
  function move(event:ReactPointerEvent<HTMLDivElement>){
    const current=drag.current;if(!current||length==null)return;
    if(!current.moved&&Math.abs(event.clientX-current.x)<4)return;
    if(!current.moved)onDragging(true);
    current.moved=true;
    const at=secondsAt(event.clientX);
    if(current.mode==='start')onSelect(Math.min(at,current.end-MIN_PART),current.end);
    else if(current.mode==='end')onSelect(current.start,Math.max(at,current.start+MIN_PART));
    else if(current.mode==='move'){const part=current.end-current.start,begin=Math.max(0,Math.min(length-part,current.start+at-current.anchor));onSelect(begin,begin+part);}
    else if(Math.abs(at-current.anchor)>=MIN_PART)onSelect(Math.min(at,current.anchor),Math.max(at,current.anchor));
  }
  function up(event:ReactPointerEvent<HTMLDivElement>){const current=drag.current;drag.current=null;if(current?.moved)onDragging(false);else if(current)onSeek(secondsAt(event.clientX));}
  const tag=(seconds:number)=>`${Math.max(0,Math.min(100,(seconds-from)/Math.max(0.001,to-from)*100))}%`;
  return <div className="audio-wave">
    {!whole&&length!=null?<div className="audio-wave-tags" aria-hidden="true"><span style={{left:tag(start)}}>{clock(start)}</span><span style={{left:tag(end)}}>{clock(end)}</span></div>:null}
    <div ref={box} className={`audio-wave-box${disabled?' disabled':''}`} role="group" aria-label="Audio waveform. Drag to choose the part." onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={()=>{if(drag.current?.moved)onDragging(false);drag.current=null;}}>
      <canvas ref={canvas}/>
      {!peaks&&!failed?<span className="audio-wave-note">Reading the waveform…</span>:null}
      {failed?<span className="audio-wave-note">Could not read the waveform.</span>:null}
    </div>
    <div className="audio-wave-ruler"><span>{clock(from)}</span><span>{clock(cursor)}</span><span>{clock(to)}</span></div>
  </div>;
}

/** The user's own soundtrack for a video: the video is made to it and it is the video's sound. */
export function AudioGuide({api,value,onChange,disabled=false,follow=true,onFollow,onSeconds}:{api:Api;value:string|null;onChange:(id:string|null)=>void;disabled?:boolean;follow?:boolean;onFollow?:(follow:boolean)=>void;onSeconds?:(seconds:number|null)=>void}){
  const [busy,setBusy]=useState(false),[error,setError]=useState('');
  const [section,setSection]=useState<Section|null>(null),[loaded,setLoaded]=useState<{source:string;seconds:number}|null>(null);
  const [cursor,setCursor]=useState(0),[playing,setPlaying]=useState(false),[zoom,setZoom]=useState<{from:number;to:number}|null>(null),[dragging,setDragging]=useState(false);
  // The length of the file in the player, only once that same file was read.
  const length=section&&loaded?.source===section.source?loaded.seconds:null;
  const player=useRef<HTMLAudioElement>(null),stopAt=useRef<number|null>(null),frame=useRef(0);
  // The id this component sent itself: a section cut from the file must not reset the section.
  const sent=useRef<string|null>(null);
  const id=useId();
  async function upload(file?:File){
    if(!file)return;
    setBusy(true);setError('');
    try{const body=new FormData();body.append('file',file);const item=await api('/api/audio-uploads',{method:'POST',body});onChange(item.id);}
    catch(e){setError((e as Error).message);}
    finally{setBusy(false);}
  }
  // A new upload or a restored job: a saved section opens as the whole file with that section chosen.
  useEffect(()=>{
    if(!value){setSection(null);sent.current=null;return;}
    if(value===sent.current)return;
    let alive=true;
    setSection({source:value,start:0,end:null});setZoom(null);setCursor(0);
    api(`/api/audio-uploads/${value}/part`).then((saved:Section)=>{if(alive)setSection(saved);}).catch(()=>{});
    return()=>{alive=false;};
  },[api,value]);
  const end=section?.end!=null&&length!=null&&section.end>=length-0.01?null:section?.end??null;
  const whole=!section||(section.start<=0&&end===null);
  useEffect(()=>{
    // The part is cut once the drag on the waveform ends, not at every step of it.
    if(!section||dragging)return;
    const seconds=length==null?null:Math.max(0,(end??length)-section.start);
    if(whole){
      if(value!==section.source){sent.current=section.source;onChange(section.source);}
      setError('');onSeconds?.(length);
      return;
    }
    if(end!==null&&end<=section.start+0.05){setError('The end must come after the start.');return;}
    if(length!=null&&section.start>=length){setError('The start is after the end of the audio.');return;}
    let alive=true;
    const timer=window.setTimeout(()=>{
      setBusy(true);
      api(`/api/audio-uploads/${section.source}/part`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({start:section.start,end})})
        .then(item=>{if(!alive)return;sent.current=item.id;onChange(item.id);setError('');onSeconds?.(seconds);})
        .catch(e=>{if(alive)setError((e as Error).message);})
        .finally(()=>setBusy(false));
    },500);
    return()=>{alive=false;clearTimeout(timer);};
  // eslint-disable-next-line react-hooks/exhaustive-deps
  },[section?.source,section?.start,end,length,dragging]);
  // The playhead follows the player smoothly while it plays.
  useEffect(()=>{
    if(!playing)return;
    const tick=()=>{const audio=player.current;if(audio){setCursor(audio.currentTime);if(stopAt.current!=null&&audio.currentTime>=stopAt.current){audio.pause();stopAt.current=null;}}frame.current=requestAnimationFrame(tick);};
    frame.current=requestAnimationFrame(tick);
    return()=>cancelAnimationFrame(frame.current);
  },[playing]);
  const change=(next:Partial<Section>)=>setSection(s=>s&&{...s,...next});
  function select(start:number,finish:number){if(length==null)return;change({start:exact(Math.max(0,start)),end:finish>=length-0.01?null:exact(Math.min(length,finish))});}
  function seek(seconds:number){const audio=player.current;if(audio)audio.currentTime=seconds;setCursor(seconds);}
  function playPart(){
    const audio=player.current;if(!audio||!section)return;
    if(playing&&stopAt.current!=null){audio.pause();return;}
    audio.currentTime=section.start;stopAt.current=end??null;setCursor(section.start);void audio.play();
  }
  const partEnd=end??length??0;
  const view=zoom&&length!=null?zoom:{from:0,to:length??1};
  function zoomToPart(){if(!section||length==null)return;const pad=Math.max(0.5,(partEnd-section.start)*0.15);setZoom({from:Math.max(0,section.start-pad),to:Math.min(length,partEnd+pad)});}
  const drop=useFileDrop(files=>void upload(files[0]),disabled||busy);
  return <div className={`field audio-guide drop-target${drop.dragging?' dragging':''}`} {...drop.bind}>
    <label>Your audio <small>Optional</small></label>
    {section?<>
      {length!=null?<Waveform api={api} source={section.source} length={length} from={view.from} to={view.to} start={section.start} end={partEnd} cursor={cursor} disabled={disabled} onSelect={select} onSeek={seek} onDuration={seconds=>setLoaded(l=>l?.source===section.source?l:{source:section.source,seconds})} onDragging={setDragging}/>:null}
      <div className="audio-guide-file"><audio ref={player} controls preload="metadata" src={`/api/audio-uploads/${section.source}`} onLoadedMetadata={e=>{const seconds=e.currentTarget.duration,source=e.currentTarget.currentSrc.split('/').pop()||'';if(Number.isFinite(seconds))setLoaded({source,seconds});}} onPlay={()=>setPlaying(true)} onPause={()=>{setPlaying(false);stopAt.current=null;}} onEnded={()=>setPlaying(false)} onSeeked={e=>setCursor(e.currentTarget.currentTime)}/><button type="button" className="icon-button" aria-label="Remove your audio" disabled={disabled} onClick={()=>{onChange(null);onSeconds?.(null);}}>×</button></div>
      <div className="audio-guide-part">
        <button type="button" className="button secondary audio-guide-play" disabled={length==null} onClick={playPart}>{playing&&stopAt.current!=null?'Pause':'Play part'}</button>
        <div className="field"><label htmlFor={`${id}-start`}>Start (seconds)</label><input id={`${id}-start`} type="number" min={0} max={length??undefined} step={.01} disabled={disabled} value={section.start} onChange={e=>change({start:Math.max(0,exact(e.target.valueAsNumber||0))})}/></div>
        <div className="field"><label htmlFor={`${id}-end`}>End (seconds)</label><input id={`${id}-end`} type="number" min={0} max={length??undefined} step={.01} disabled={disabled} placeholder="To the end" value={end??''} onChange={e=>change({end:Number.isFinite(e.target.valueAsNumber)&&e.target.valueAsNumber>0?exact(e.target.valueAsNumber):null})}/></div>
        <span className="audio-guide-actions">
          {zoom?<button type="button" className="text-button" onClick={()=>setZoom(null)}>Show all</button>:!whole?<button type="button" className="text-button" onClick={zoomToPart}>Zoom to part</button>:null}
          {!whole?<button type="button" className="text-button" disabled={disabled} onClick={()=>{change({start:0,end:null});setZoom(null);}}>Whole audio</button>:null}
        </span>
      </div>
      {length!=null?<small className="audio-guide-range">{whole?`Whole audio, ${clock(length)}. Drag on the waveform to choose a part.`:`Part ${clock(section.start)} to ${clock(partEnd)}, ${(partEnd-section.start).toFixed(2)} s of ${clock(length)}`}</small>:null}
    </>
      :<div className="input-sources"><FilePicker className="button secondary audio-guide-add" accept=".mp3,.wav,.m4a,.flac,.ogg" disabled={disabled||busy} onFiles={files=>void upload(files[0])}>{busy?'Uploading…':'Add audio'}</FilePicker><CaptureButton kind="audio" disabled={disabled||busy} onFile={file=>void upload(file)}/></div>}
    {value&&onFollow?<label className="checkbox-label audio-guide-follow"><input type="checkbox" checked={follow} disabled={disabled} onChange={e=>onFollow(e.target.checked)}/>Video as long as the audio</label>:null}
    {error?<small role="alert" className="audio-guide-error">{error}</small>:null}
  </div>;
}
