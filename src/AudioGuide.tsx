import {useState} from 'react';
import type {Api} from './ModelSettings';
import {FilePicker} from './FilePicker';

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
  return <div className="field audio-guide">
    <label>Your audio <small>Optional</small></label>
    {value?<div className="audio-guide-file"><audio controls preload="metadata" src={`/api/audio-uploads/${value}`} onLoadedMetadata={e=>onSeconds?.(Number.isFinite(e.currentTarget.duration)?e.currentTarget.duration:null)}/><button type="button" className="icon-button" aria-label="Remove your audio" disabled={disabled} onClick={()=>{onChange(null);onSeconds?.(null);}}>×</button></div>
      :<FilePicker className="button secondary audio-guide-add" accept=".mp3,.wav,.m4a,.flac,.ogg" disabled={disabled||busy} onFiles={files=>void upload(files[0])}>{busy?'Uploading…':'Add audio'}</FilePicker>}
    {value&&onFollow?<label className="checkbox-label audio-guide-follow"><input type="checkbox" checked={follow} disabled={disabled} onChange={e=>onFollow(e.target.checked)}/>Video as long as the audio</label>:null}
    {error?<small role="alert" className="audio-guide-error">{error}</small>:null}
  </div>;
}
