import {useEffect,useId,useRef,useState} from 'react';
import type {Api} from './ModelSettings';
import {FilePicker} from './FilePicker';
import {CaptureButton,useFileDrop} from './MediaCapture';

/** The whole uploaded file and the section of it that the video uses; end null means to the end of the file. */
type Section={source:string;start:number;end:number|null};
const tenths=(seconds:number)=>Math.round(seconds*10)/10;

/** The user's own soundtrack for a video: the video is made to it and it is the video's sound. */
export function AudioGuide({api,value,onChange,disabled=false,follow=true,onFollow,onSeconds}:{api:Api;value:string|null;onChange:(id:string|null)=>void;disabled?:boolean;follow?:boolean;onFollow?:(follow:boolean)=>void;onSeconds?:(seconds:number|null)=>void}){
  const [busy,setBusy]=useState(false),[error,setError]=useState('');
  const [section,setSection]=useState<Section|null>(null),[loaded,setLoaded]=useState<{source:string;seconds:number}|null>(null);
  // The length of the file in the player, only once the player has read that same file.
  const length=section&&loaded?.source===section.source?loaded.seconds:null;
  const player=useRef<HTMLAudioElement>(null),stopAt=useRef<number|null>(null);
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
    setSection({source:value,start:0,end:null});
    api(`/api/audio-uploads/${value}/part`).then((saved:Section)=>{if(alive)setSection(saved);}).catch(()=>{});
    return()=>{alive=false;};
  },[api,value]);
  const end=section?.end!=null&&length!=null&&section.end>=length-0.05?null:section?.end??null;
  const whole=!section||(section.start<=0&&end===null);
  useEffect(()=>{
    if(!section)return;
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
  },[section?.source,section?.start,end,length]);
  const change=(next:Partial<Section>)=>setSection(s=>s&&{...s,...next});
  const now=()=>tenths(player.current?.currentTime||0);
  function markStart(){const start=now();change({start,...(section?.end!=null&&section.end<=start?{end:null}:{})});}
  function markEnd(){const at=now();if(section&&at>section.start)change({end:at});}
  function playPart(){
    const audio=player.current;if(!audio||!section)return;
    audio.currentTime=section.start;stopAt.current=end;void audio.play();
  }
  function stopAtEnd(){const audio=player.current;if(audio&&stopAt.current!=null&&audio.currentTime>=stopAt.current){audio.pause();stopAt.current=null;}}
  const drop=useFileDrop(files=>void upload(files[0]),disabled||busy);
  return <div className={`field audio-guide drop-target${drop.dragging?' dragging':''}`} {...drop.bind}>
    <label>Your audio <small>Optional</small></label>
    {section?<>
      <div className="audio-guide-file"><audio ref={player} controls preload="metadata" src={`/api/audio-uploads/${section.source}`} onLoadedMetadata={e=>{const seconds=e.currentTarget.duration,source=e.currentTarget.currentSrc.split('/').pop()||'';if(Number.isFinite(seconds))setLoaded({source,seconds});}} onTimeUpdate={stopAtEnd} onPause={()=>{stopAt.current=null;}}/><button type="button" className="icon-button" aria-label="Remove your audio" disabled={disabled} onClick={()=>{onChange(null);onSeconds?.(null);}}>×</button></div>
      <div className="audio-guide-part">
        <div className="field"><label htmlFor={`${id}-start`}>Start (seconds)</label><span className="audio-guide-time"><input id={`${id}-start`} type="number" min={0} max={length??undefined} step={.1} disabled={disabled} value={section.start} onChange={e=>change({start:Math.max(0,tenths(e.target.valueAsNumber||0))})}/><button type="button" className="text-button" disabled={disabled} onClick={markStart}>Mark start</button></span></div>
        <div className="field"><label htmlFor={`${id}-end`}>End (seconds)</label><span className="audio-guide-time"><input id={`${id}-end`} type="number" min={0} max={length??undefined} step={.1} disabled={disabled} placeholder="To the end" value={end??''} onChange={e=>change({end:Number.isFinite(e.target.valueAsNumber)&&e.target.valueAsNumber>0?tenths(e.target.valueAsNumber):null})}/><button type="button" className="text-button" disabled={disabled} onClick={markEnd}>Mark end</button></span></div>
        <button type="button" className="text-button" onClick={playPart}>Play part</button>
        {!whole?<button type="button" className="text-button" disabled={disabled} onClick={()=>change({start:0,end:null})}>Whole audio</button>:null}
      </div>
      {!whole&&length!=null?<small className="audio-guide-range">Uses {section.start.toFixed(1)} s to {(end??length).toFixed(1)} s ({((end??length)-section.start).toFixed(1)} s of {length.toFixed(1)} s)</small>:null}
    </>
      :<div className="input-sources"><FilePicker className="button secondary audio-guide-add" accept=".mp3,.wav,.m4a,.flac,.ogg" disabled={disabled||busy} onFiles={files=>void upload(files[0])}>{busy?'Uploading…':'Add audio'}</FilePicker><CaptureButton kind="audio" disabled={disabled||busy} onFile={file=>void upload(file)}/></div>}
    {value&&onFollow?<label className="checkbox-label audio-guide-follow"><input type="checkbox" checked={follow} disabled={disabled} onChange={e=>onFollow(e.target.checked)}/>Video as long as the audio</label>:null}
    {error?<small role="alert" className="audio-guide-error">{error}</small>:null}
  </div>;
}
