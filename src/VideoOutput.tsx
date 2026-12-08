import {useEffect,useState} from 'react';
import {LiveJobSettings,type SavedJob} from './JobQueue';
import type {ModelState} from './ModelSettings';
import {VideoProgress} from './VideoProgress';
import {GenerationTiming} from './GenerationTiming';
import {SendVideoTo,type SendVideo} from './SendVideoTo';
import './video-output.css';
import {ShowInFolder} from './ShowInFolder';
import {videoSeconds} from './duration';

export function VideoOutput({job,result,busy,clock,models,onSendVideo,upscale=false,frames=false}:{job:SavedJob|null;result:SavedJob|null;busy:boolean;clock:number;models:ModelState|null;onSendVideo:SendVideo;upscale?:boolean;frames?:boolean}){
  const [view,setView]=useState<'live'|'result'>(busy?'live':'result');
  const [previewError,setPreviewError]=useState(false),[playError,setPlayError]=useState(false);
  useEffect(()=>{setView(busy?'live':'result');},[busy,job?.id]);
  useEffect(()=>{setPreviewError(false);},[job?.preview_url,job?.preview_updated_at]);
  useEffect(()=>{setPlayError(false);},[result?.id,result?.video_url]);
  const live=busy&&view==='live';
  const preview=live&&job?.preview_url&&!previewError;
  return <>
    <div className="section-heading"><h2>{live?'Live preview':upscale?'Upscaled video':'Result'}</h2><small>{live?(job?.preview_chunk?`Section ${job.preview_chunk}`:job?.preview_step?`Step ${job.preview_step}`:'In progress'):result?.width?`${result.width} × ${result.height}${result.duration_seconds!=null?` · ${videoSeconds(result.duration_seconds)}`:''}`:'MP4'}</small></div>{live?<LiveJobSettings job={job} models={models}/>:null}
    {busy&&result?<div className="reference-preview-tabs"><button className={view==='live'?'active':''} onClick={()=>setView('live')}>Live preview</button><button className={view==='result'?'active':''} onClick={()=>setView('result')}>Previous result</button></div>:null}
    <div className="shared-video-output">
      {preview?<img src={`${job!.preview_url}?v=${job!.preview_updated_at}`} alt={frames?'The latest finished frame':upscale?'Upscaled frames from the latest completed section':'Approximate video from the latest generation step'} onError={()=>setPreviewError(true)}/>:live&&job?.kind==='kie-video'?<div className="video-empty"><strong>Your video will appear here</strong></div>:live?<div className="video-empty"><strong>{previewError?'Preview could not be loaded':job?.preview_unavailable?'Live preview is unavailable':'Preparing your preview'}</strong><span>{job?.preview_unavailable||previewError?'Processing continues. The finished video will appear here.':frames?'The preview appears when the first frames are finished.':upscale?'The preview appears when the first section has finished.':'The first preview appears after the first generation step.'}</span></div>:result?.video_url?<video key={result.id+result.video_url} controls playsInline preload="metadata" poster={result.poster_url} src={result.video_url} onError={()=>setPlayError(true)}/>:<div className="video-empty"><strong>Your video will appear here</strong></div>}
    </div>
    {preview?<p className="reference-preview-caption">{frames?'Latest finished frame · updates as more frames finish.':upscale?'Completed section · updates as more frames finish.':'Intermediate result · updates after each generation step.'}</p>:null}
    {busy&&job?<VideoProgress job={job} clock={clock}/>:null}
    {!live&&result?<><GenerationTiming job={result} models={models}/><div className="result-actions"><SendVideoTo jobId={result.id} onSend={onSendVideo}/><a className="button secondary" href={`${result.video_url}?download=true`}>Download video</a><a className="text-button" href={`/api/jobs/${result.id}/metadata`}>Download settings</a><ShowInFolder jobId={result.id}/></div>{playError?<small role="alert" className="send-video-error">This video could not be played. Try downloading it to view the saved file.</small>:null}</>:null}
  </>;
}
