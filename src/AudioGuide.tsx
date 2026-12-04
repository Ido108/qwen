import {useState} from 'react';
import type {Api} from './ModelSettings';
import {FilePicker} from './FilePicker';
import {CaptureButton,useFileDrop} from './MediaCapture';

/** The user's own soundtrack for a video: the video is made to it and it is the video's sound. */
export function AudioGuide({api,value,onChange,disabled=false,follow=true,onFollow,onSeconds}:{api:Api;value:string|null;onChange:(id:string|null)=>void;disabled?:boolean;follow?:boolean;onFollow?:(follow:boolean)=>void;onSeconds?:(seconds:number|null)=>void}){
  const [busy,setBusy]=useState(false),[error,setError]=useState('');
  async function upload(file?:File){
    if(!file)return;
    setBusy(true);setError('');
    try{const body=new FormData();body.append('file',file);const item=await api('/api/audio-uploads',{method:'POST',body});onChange(item.id);}
    catch(e){setError((e as Error).message);}
    finally{setBusy(false);}
  }
  const drop=useFileDrop(files=>void upload(files[0]),disabled||busy);
  return <div className={`field audio-guide drop-target${drop.dragging?' dragging':''}`} {...drop.bind}>
    <label>Your audio <small>Optional</small></label>
    {value?<div className="audio-guide-file"><audio controls preload="metadata" src={`/api/audio-uploads/${value}`} onLoadedMetadata={e=>onSeconds?.(Number.isFinite(e.currentTarget.duration)?e.currentTarget.duration:null)}/><button type="button" className="icon-button" aria-label="Remove your audio" disabled={disabled} onClick={()=>{onChange(null);onSeconds?.(null);}}>×</button></div>
      :<div className="input-sources"><FilePicker className="button secondary audio-guide-add" accept=".mp3,.wav,.m4a,.flac,.ogg" disabled={disabled||busy} onFiles={files=>void upload(files[0])}>{busy?'Uploading…':'Add audio'}</FilePicker><CaptureButton kind="audio" disabled={disabled||busy} onFile={file=>void upload(file)}/></div>}
    {value&&onFollow?<label className="checkbox-label audio-guide-follow"><input type="checkbox" checked={follow} disabled={disabled} onChange={e=>onFollow(e.target.checked)}/>Video as long as the audio</label>:null}
    {error?<small role="alert" className="audio-guide-error">{error}</small>:null}
  </div>;
}
