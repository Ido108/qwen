import {useEffect,useRef,useState} from 'react';
import {jobKindLabel,jobSettings,type QueueState,type SavedJob} from './JobQueue';
import {formatDuration} from './duration';
import {upscaleFraction,upscaleStageLabel} from './upscaleProgress';
import {PORTRAIT_KINDS} from './portraitControls';
import {engineWhole,passSteps,phaseFrames,useHighest} from './VideoProgress';
import {partView} from './partProgress';
import './queue-activity.css';

export function stageLabel(job:SavedJob){
  // A long video runs in parts, and every part repeats the stages: the part and what happens to it, as on its card.
  if(job.status!=='running'||!(job.total_parts>1)||!(job.part||job.parts_phase==='prepare'))return jobStage(job);
  const view=partView(job);
  return `Part ${view.part} of ${view.parts} · ${view.label}`;
}
function jobStage(job:SavedJob){
  if(job.status==='queued')return 'Waiting';
  // Upscale stages (encode, upscale, decode frames) have their own progress text from the worker.
  if((job.kind==='upscale'||job.kind==='image-upscale'||PORTRAIT_KINDS.includes(job.kind||''))&&job.message&&job.status==='running')return job.message;
  if(job.stage==='encoding')return job.conditioning_reused?'Reusing prompt and inputs':job.request.images?.length?'Processing prompt and images':'Processing prompt';
  const labels:Record<string,string>={downloading_models:'Downloading model',waiting_for_download:'Waiting for download',loading:'Loading model',loading_model:'Loading model',rewriting:'Preparing prompt',encoding:'Preparing images',generating:'Generating',upscaling:'Upscaling',training:'Training',captioning:'Writing captions',loading_caption_model:'Loading caption model',downloading_caption_model:'Downloading caption model',saving:'Saving result',muxing_audio:'Adding audio',downloading:'Saving result',uploading:'Sending files',waiting:'Waiting for processing',processing:'Processing',complete:'Finishing',decoding:'Decoding'};
  return labels[job.stage]||job.message||'Preparing';
}
export function stepLabel(job:SavedJob){
  if(job.kind==='image-upscale')return upscaleStageLabel(job);
  if(PORTRAIT_KINDS.includes(job.kind||''))return phaseFrames(job)?`Frame ${job.step||0} of ${job.total_steps}`:'';
  if(job.stage==='generating'&&job.total_steps>0&&passSteps(job).label){const view=passSteps(job);return `${view.label} · Step ${view.step} of ${view.steps}`;}
  return ['generating','upscaling','training','captioning'].includes(job.stage)&&job.total_steps>0
    ?`${job.kind==='upscale'?'Batch':job.stage==='captioning'?'Image':'Step'} ${job.step||0} of ${job.total_steps}`:'';
}

/** One persistent status for the whole queue, independent of the last submitted job. */
export function QueueActivity({state,error,onOpen,onView,onResume,onStop,stopping=false,modelTitle}:{state:QueueState;error:string;onOpen:()=>void;onView:(job:SavedJob)=>void;onResume?:()=>void;onStop?:(id:string)=>void;stopping?:boolean;modelTitle?:(id:string)=>string}){
  const tracked=useRef(new Set<string>());
  const [finished,setFinished]=useState<SavedJob|null>(null);
  const [now,setNow]=useState(Date.now());
  useEffect(()=>{
    const ended=state.recent.filter(job=>tracked.current.has(job.id)&&['succeeded','failed','cancelled'].includes(job.status));
    for(const job of ended)tracked.current.delete(job.id);
    if(ended.length)setFinished(ended[0]);
    if(state.active)tracked.current.add(state.active.id);
    for(const job of state.pending)tracked.current.add(job.id);
  },[state]);
  useEffect(()=>{if(!state.active)return;const timer=window.setInterval(()=>setNow(Date.now()),1000);return()=>clearInterval(timer);},[state.active?.id]);
  const active=state.active,waiting=state.pending.length;
  // The engine's position in its whole run moves the bar; the frames it counts restart in every phase of a lip sync.
  const engine=active?engineWhole(active):null;
  const position=useHighest(active?.id||'',engine??0);
  if(!active&&!waiting&&!state.paused&&!error&&!finished)return null;
  const stage=active?stageLabel(active):state.paused?'Queue paused':waiting?'Starting next job':error?'Connection lost':'';
  const steps=active?stepLabel(active):'';
  const download=active?.stage==='downloading_models';
  // An image upscale moves its bar by stage and by time inside the stage (upscaleProgress.ts).
  const upscale=active?.kind==='image-upscale'&&active.status==='running'&&!download&&active.progress!==undefined;
  const maximum=active?(download?active.download_total_bytes:engine!==null?1:upscale?100:steps?active.total_steps:0):0;
  const value=active?(download?active.download_completed_bytes:engine!==null?position:upscale?Math.round(upscaleFraction(active,now)*100):active.step):0;
  const elapsed=active?.started_at?Math.max(0,Math.floor(now/1000-active.started_at)):0;
  // The worker measures each sampling step; the time left is the steps still to run at that pace.
  const perStep=active?.stage==='generating'?Number(active.sampling_step_seconds)||0:0;
  const left=perStep&&active&&active.total_steps>active.step?Math.round(perStep*(active.total_steps-(active.step||0))):0;
  const times=[steps,perStep?`${perStep.toFixed(1)} s per step`:'',elapsed?`${formatDuration(elapsed)} total`:'',left?`about ${formatDuration(left)} left`:''].filter(Boolean).join(' · ');
  const settings=active?jobSettings(active,modelTitle):'';
  return <section className="queue-activity" aria-label="Generation status">
    {active||waiting||state.paused||error?<div className="queue-activity-main">
      {active?<span className="queue-activity-icon" aria-hidden="true"><span className="spinner-ring"/></span>:null}
      <div className="queue-activity-copy">
        <div className="queue-activity-title"><strong role="status">{active?`${jobKindLabel(active)} · ${stage}`:stage}</strong><span>{times}</span></div>
        <div className="queue-activity-detail">{settings?<span className="queue-activity-settings" title={settings}>{settings}</span>:null}<span>{waiting?`${waiting} waiting${state.paused?' · Queue paused':''}`:state.paused?(active?'Current job continues · New jobs wait':'New jobs wait until you resume the queue'):''}</span>{error?<span className="queue-reconnecting">Reconnecting · Last known progress</span>:null}</div>
        {active?<progress aria-label={download?'Model download progress':'Current stage progress'} value={maximum?value||0:undefined} max={maximum||1}/>:null}
      </div>
      {active&&onStop&&active.status==='running'?<button className="text-button queue-activity-stop" disabled={stopping} onClick={()=>onStop(active.id)} title="Stop the running job">{stopping?'Stopping…':'Stop'}</button>:null}
      {state.paused&&onResume?<button className="text-button queue-activity-resume" onClick={onResume}>Resume queue</button>:null}
      <button className="button secondary queue-activity-open" onClick={onOpen}><span>Queue</span><b>{waiting+(active?1:0)}</b></button>
    </div>:null}
    {finished?<div className={`queue-finished ${finished.status==='failed'?'failed':''}`}>
      <span role="status">{finished.status==='succeeded'?<span aria-hidden="true">✓</span>:finished.status==='cancelled'?<span aria-hidden="true">×</span>:null} {jobKindLabel(finished)} {finished.status==='succeeded'?'ready':finished.status==='failed'?'failed':'cancelled'}</span>
      <button className="text-button" onClick={()=>{if(finished.status==='succeeded')onView(finished);else onOpen();setFinished(null);}}>{finished.status==='succeeded'?'View result':'View details'}</button>
      <button className="icon-button" aria-label="Dismiss job update" onClick={()=>setFinished(null)}><span className="glyph" aria-hidden="true">×</span></button>
    </div>:null}
  </section>;
}
