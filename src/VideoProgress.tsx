import {useEffect,useRef,useState} from 'react';
import type {SavedJob} from './JobQueue';
import type {Api,ModelEntry} from './ModelSettings';
import {ModelDownloadProgress} from './ModelDownloadProgress';
import {formatDuration as time} from './duration';
import {formatClipTime} from './referenceTiming';
import {PORTRAIT_KINDS} from './portraitControls';
import {inParts,partRanges,partRetryNote,partStateSeconds,partView} from './partProgress';
import './video-progress.css';

type Step={label:string;stages:string[]};
// Up to 2.9 GB of H3 weights in RAM did not change the step time on the RTX 5090 (10.13 s per step with 2.9 GB
// and with 1.0 GB, measured 2026-11-15), so smaller amounts show no warning.
const OFFLOAD_WARNING_GB=4;
const START=['queued','downloading_models','waiting_for_download','loading','uploading','waiting','processing'];
const SAVE=['saving','muxing_audio','downloading','complete'];

/** The user-facing stages of a job, in the order the backend workers run them. */
function stagePlan(job:SavedJob):Step[]{
  const r=job.request||{};const plan:Step[]=[];
  const add=(label:string,stages:string[],when=true)=>{if(when)plan.push({label,stages});};
  if(job.kind==='kie-video'){
    add('Send files',['queued','uploading']);add('Wait',['waiting']);add('Generate',['generating']);add('Save video',SAVE);
    return plan;
  }
  if(job.kind==='upscale'){
    add('Prepare',START);add('Load model',['loading_model']);add('Read frames',['encoding']);
    add('Upscale frames',['upscaling']);add('Decode frames',['decoding']);add('Save video',SAVE);
    return plan;
  }
  if(job.kind==='multi-reference'){
    // The stage names of both engines of this page: LTX 2.5 (ltx_engine) and MiniMax H3 (video_engine).
    add('Prepare inputs',[...START,'reading_references']);add('Load text encoder',['loading_encoder','initializing_video','loading_encoder_gpu']);
    add('Encode prompt and voices',['encoding_text','loading_video_vae','encoding_audio','loading_vae_gpu','preparing_conditioning','encoding_prompt','encoding_reference_image','encoding_guide','encoding_source_video','loading_audio_vae','loading_audio_encoder_gpu','encoding_source_audio']);
    add('Load model and references',['loading_model','encoding_references','loading_model_gpu']);
    add(r.refine?'Generate and refine':'Generate',['generating','upscaling_latent']);
    add('Decode',['decoding','decoding_audio','releasing_model','loading_video_decoder','loading_decoder_gpu','loading_audio_decoder','loading_audio_decoder_gpu']);add('Save video',SAVE);
    return plan;
  }
  if(PORTRAIT_KINDS.includes(job.kind||'')){
    add('Install tools',['installing'],job.stage==='installing'||!!job.stage_seconds?.installing);add('Prepare',START.filter(stage=>stage!=='processing'));
    add(job.kind==='animate'?(job.engine_stage==='lip_sync'?'Lip sync':'Animate'):job.kind==='lipsync'?'Lip sync':job.kind==='face-restore'?'Restore faces':'Extract audio',['processing']);add('Save',SAVE);
    return plan;
  }
  const reference=job.kind==='reference-video';
  add('Prepare',START);
  add('Read source video',['decoding_source','reading_audio','reading_references'],reference);
  add('Enhance prompt',['rewriting'],!!r.enhance);
  add('Build camera guide',['camera_depth','camera_warp'],reference&&r.workflow==='crossview'&&!r.warp_video);
  add('Load text encoder',['initializing_video','loading_encoder','loading_encoder_gpu']);
  add(reference?'Encode prompt and video':r.mode==='image'?'Encode prompt and images':'Encode prompt',
    ['loading_video_vae','loading_vae_gpu','preparing_conditioning','encoding_prompt','encoding_reference_image','loading_audio_vae','loading_audio_encoder_gpu','encoding_source_video','encoding_source_audio','encoding_guide','preparing_parts']);
  add('Load video model',['loading_model','loading_model_gpu']);add('Generate',['generating']);add('Decode',['releasing_model','loading_video_decoder','loading_decoder_gpu','loading_audio_decoder','loading_audio_decoder_gpu','decoding','decoding_audio','checking_part','saving_part']);add('Save video',SAVE);
  return plan;
}

/** The steps of the pass that runs now. A part with several face shots makes each shot in its own pass, and Replace
 *  subjects first runs two passes; the worker counts the steps of all of them as one (2 shots of 8 steps: 16). */
/** The shots of the part that is made now, or 0. The shot numbers a job holds can be those of a part prepared
 *  earlier: a part made shot by shot counts the steps of all its shots (2 shots of 20 steps: 40), so shot numbers
 *  with another step count belong to another part. */
export function shotCount(job:SavedJob){
  const shots=job.total_shots>1&&job.shot?job.total_shots:0,own=Number(job.request?.steps)||0,steps=job.total_steps||0;
  return shots&&own&&steps&&steps!==own*shots?0:shots;
}

export function passSteps(job:SavedJob){
  const step=job.step||0,steps=job.total_steps||0;
  const shots=shotCount(job);
  const pass=typeof job.phase==='string'&&job.phase?(job.phase==='Changing camera view'?2:1):0;
  const passes=shots||(pass?2:1),index=shots?job.shot-1:pass?pass-1:0;
  if(passes<2||!steps||steps%passes)return {step,steps,label:''};
  const each=steps/passes;
  return {step:Math.min(each,Math.max(0,step-index*each)),steps:each,label:shots?`Shot ${job.shot} of ${shots}`:`Pass ${pass} of 2`};
}

/** The smallest length on the MiniMax H3 grid (17k+5 frames) that holds `frames`, as backend/reference_shots.grid_length. */
const gridLength=(frames:number)=>{let length=Math.max(5,frames);while(length%17!==5)length++;return length;};

/** Frame edges of the parts of a long video, as backend/long_faceswap.part_plan makes them: parts of `part` frames, each
 *  later one starting 5 frames early; a last part under `shortest` frames joins the one before it when that still fits
 *  one pass of the model. */
export function partPlanEdges(total:number,part:number,shortest=60,maximum=362){
  const edges=[0,Math.min(total,part)];
  while(edges[edges.length-1]<total)edges.push(Math.min(total,edges[edges.length-1]+part-5));
  const n=edges.length;
  if(n>2&&edges[n-1]-edges[n-2]<shortest&&gridLength(edges[n-1]-edges[n-3]+(n>3?5:0))<=maximum)edges.splice(n-2,1);
  return edges;
}

/** The edges a job used: its part length (124 frames before the choice existed); the part count tells the older join rule. */
function partEdges(total:number,parts:number,part:number){
  const current=partPlanEdges(total,part);
  return current.length-1===parts?current:partPlanEdges(total,part,17,Infinity);
}

/** Where a portrait engine job is in its whole run, 0 to 1, while the engine works; null for every other job. */
export const engineWhole=(job:SavedJob)=>job.stage==='processing'&&PORTRAIT_KINDS.includes(job.kind||'')&&typeof job.engine_progress==='number'?job.engine_progress as number:null;

/** The engine counts the frames of the phase that runs now. The lip sync pass of an animation opens with a count of
 *  0 of all frames that most lip sync models never move: that count is left out. */
export const phaseFrames=(job:SavedJob)=>job.stage==='processing'&&job.total_steps>0&&PORTRAIT_KINDS.includes(job.kind||'')&&!(job.kind==='animate'&&job.engine_stage==='lip_sync'&&!job.step);

/** The highest value seen for one job, so the bar that shows it only moves forward: a part that is made again starts
 *  over, and a phase inside the lip sync counts from 0 again. Kept while the component is mounted. */
export function useHighest(id:string,value:number){
  const high=useRef({id:'',value:0});
  if(high.current.id!==id)high.current={id,value:0};
  return high.current.value=Math.max(high.current.value,value);
}

export function VideoProgress({job,clock}:{job:SavedJob;clock:number}){
  const view=inParts(job)?partView(job):null;
  const engine=engineWhole(job);
  const highest=useHighest(job.id,view?view.saved+view.inPart:engine??0);
  const end=job.finished_at?job.finished_at*1000:clock;
  const total=job.started_at?Math.max(0,(end-job.started_at*1000)/1000):0;
  const stageTime=job.stage_started_at?Math.max(0,(end-job.stage_started_at*1000)/1000):0;
  if(job.status==='queued'||job.stage==='queued'){
    const waited=job.created_at?Math.max(0,(clock-job.created_at*1000)/1000):0;
    return <div className="vp-card" role="status" aria-live="polite">
      <div className="vp-head"><strong>Waiting in queue</strong>{job.position?<span className="vp-badge">Position {job.position}</span>:null}</div>
      <p className="vp-message">This job starts when the jobs before it finish.</p>
      <div className="vp-times"><span>Waiting {time(waited)}</span></div>
    </div>;
  }
  const plan=stagePlan(job);
  const at=(stage:string)=>plan.findIndex(step=>step.stages.includes(stage));
  let index=at(job.stage);
  if(index<0)index=Math.max(0,...Object.keys(job.stage_seconds||{}).map(at));
  const current=plan[index];
  const next=plan[index+1];
  const upscale=job.kind==='upscale';
  const phase=typeof job.phase==='string'?job.phase:'';
  const pass=phase?(phase==='Changing camera view'?2:1):0;
  const raw=job.message||current.label;
  const message=phase&&raw.startsWith(`${phase} · `)?raw.slice(phase.length+3):raw;
  const step=job.step||0,steps=job.total_steps||0;
  let counter:{done:number;total:number;unit:string}|null=null;
  if(job.stage==='decoding_source'&&job.input_frames_total)counter={done:job.input_frames_done||0,total:job.input_frames_total,unit:'frames read'};
  else if(job.stage==='generating'&&steps>0)counter={done:step,total:steps,unit:'steps'};
  else if(upscale&&['encoding','upscaling','decoding','saving'].includes(job.stage)&&steps>1)counter={done:step,total:steps,unit:'batches'};
  else if(phaseFrames(job))counter={done:step,total:steps,unit:'frames'};
  // Steps finished before this stage started (second pass, or LTX refinement after the first 8 steps).
  const base=job.stage!=='generating'?0:pass===2?steps/2:job.kind==='multi-reference'&&job.request?.refine&&step>8?8:0;
  const measured=counter&&['generating','upscaling'].includes(job.stage)?counter.done-base:0;
  const perStep=job.stage==='generating'?(Number(job.sampling_step_seconds)||0):measured>=1?stageTime/measured:0;
  const left=perStep&&counter&&counter.done<counter.total?perStep*(counter.total-counter.done):0;
  const offloaded=Number(job.model_offloaded_weight_gb)||0;
  const onGpu=Number(job.model_gpu_weight_gb)||0;
  const chunk=upscale&&job.total_chunks>1&&job.chunk?`Clip ${job.chunk} of ${job.total_chunks}`:job.total_parts>1&&job.part?`Part ${job.part} of ${job.total_parts}${shotCount(job)?` · Shot ${job.shot} of ${job.total_shots}`:''}`:shotCount(job)?`Shot ${job.shot} of ${job.total_shots}`:'';
  if(view){
    // A long video runs in parts; every part goes through all the stages, so the part leads and the stage is secondary.
    // Preparing parts is the first step of the part that is made next (partView).
    const {part,parts,saved}=view,frames=Number(job.request?.frames)||0;
    const edges=job.kind!=='reference-video'?Array.from({length:parts+1},(_,i)=>Math.round(frames*i/parts)):partEdges(frames,parts,Number(job.request?.part_frames)||124);
    const ranges=partRanges(job,edges,frames);
    const range=(n:number)=>`${formatClipTime(ranges[n-1][0])} to ${formatClipTime(ranges[n-1][1])}`;
    const reached=saved+view.inPart;
    // part_seconds has the time of every generated part; the worker of Text / Image to video does not send it.
    const times:number[]=Array.isArray(job.part_seconds)?job.part_seconds:[];
    const perPart=times.length?times.reduce((sum,value)=>sum+value,0)/times.length:!Array.isArray(job.part_seconds)&&part>2&&reached?total/reached:0;
    const wholeLeft=perPart?perPart*view.left:0;
    const generating=view.state===1&&job.stage==='generating'&&steps>0;
    const partLeft=generating&&perStep?perStep*(steps-step):0;
    const shot=passSteps(job);
    const percent=Math.floor(100*highest/parts);
    const again=partRetryNote(job,view);
    return <div className="vp-card vp-compact" role="status" aria-live="polite" aria-label={`Part ${part} of ${parts}, ${percent}% of the whole video done`}>
      <div className="vp-row"><span className="vs-spinner" aria-hidden="true"/><span className="vp-badge">Part {part} of {parts}</span><strong>Clip {range(part)}</strong><span className="vp-muted">of {formatClipTime(frames/24)}</span>
        <span className="vp-right"><span className="vp-count">{percent}%</span> · {time(total)}{wholeLeft?<span className="vp-eta"> · about {time(wholeLeft)} left</span>:null}</span></div>
      <ol className="vp-parts" aria-label="Parts of the video">{Array.from({length:parts},(_,i)=>{const n=i+1;const state=n<=saved?'done':n===part?'current':'';const word=n<=saved?'done':n===part?'in progress':'waiting';return <li key={n} className={state} title={`Part ${n}: ${range(n)} (${word})`}><span className="sr-only">Part {n}, {range(n)}, {word}</span></li>;})}</ol>
      <div className="vp-row vp-now" title={message}><span className="vp-muted">Now:</span><strong>{view.label}</strong>
        {generating?<><span className="vp-count">{shot.label?`${shot.label} · `:''}step {shot.step} of {shot.steps}</span><progress className="vp-inline" aria-label={`Step ${shot.step} of ${shot.steps}${shot.label?`, ${shot.label.toLowerCase()}`:''} in part ${part}`} max={shot.steps} value={shot.step}/>{partLeft?<span className="vp-muted">about {time(partLeft)} left in this part</span>:null}</>
          :<span className="vp-muted">{time(partStateSeconds(job,view,end/1000))}</span>}
        {saved&&job.parts_folder?<span className="vp-muted vp-right" title={job.parts_folder||''}>{saved} part{saved>1?'s':''} saved</span>:null}</div>
      {again?<p className="vp-again">{again}</p>:null}
      {generating&&offloaded>=OFFLOAD_WARNING_GB?<p className="vp-warning"><span>{offloaded.toFixed(1)} GB of model weights are in RAM.{onGpu?` ${onGpu.toFixed(1)} GB is on the GPU.`:''} Transfers can increase generation time.</span></p>:null}
    </div>;
  }
  return <div className="vp-card" role="status" aria-live="polite">
    <div className="vp-head"><span className="vs-spinner" aria-hidden="true"/><span className="vp-badge">Stage {index+1} of {plan.length}</span><strong>{current.label}</strong>{pass?<span className="vp-badge vp-pass">Pass {pass} of 2</span>:null}{chunk?<span className="vp-badge vp-pass">{chunk}</span>:null}</div>
    <p className="vp-message" title={message}>{message}</p>
    {job.stage==='downloading_models'?<ModelDownloadProgress job={job}/>:<progress aria-label={`${current.label} progress`} max={engine!==null?1:counter?.total||1} value={engine!==null?highest:counter?counter.done:undefined}/>}
    <div className="vp-times">
      {engine!==null?<><span className="vp-count">{Math.floor(100*highest)}%</span>{counter?<span>{counter.done} / {counter.total} {counter.unit}</span>:null}</>:counter?<span className="vp-count">{job.stage==='generating'&&passSteps(job).label?`${passSteps(job).label} · step ${passSteps(job).step} of ${passSteps(job).steps}`:`${counter.done} / ${counter.total} ${counter.unit}`} · {Math.floor(100*counter.done/counter.total)}%</span>:null}
      <span>{time(stageTime)} this stage</span><span>{time(total)} total</span>
      {left?<span className="vp-eta">About {time(left)} left · {time(perStep)} per {upscale?'batch':'step'}</span>:null}
    </div>
    {job.stage==='generating'&&!step&&!job.preview_unavailable?<small className="vp-note">The first step takes longest. The preview appears after it finishes. The time estimate starts after two steps.</small>:null}
    {job.stage==='generating'&&offloaded>=OFFLOAD_WARNING_GB?<p className="vp-warning"><span>{offloaded.toFixed(1)} GB of model weights are in RAM.{onGpu?` ${onGpu.toFixed(1)} GB is on the GPU.`:''} Transfers can increase generation time.</span></p>:null}
    <ol className="vp-steps" aria-label="Stages">{plan.map((item,i)=><li key={item.label} className={i<index?'done':i===index?'current':''} title={`${i+1}. ${item.label}`}><span className="sr-only">{i+1}. {item.label}{i<index?' (done)':i===index?' (current)':''}</span></li>)}</ol>
    {next?<small className="vp-next">Next: {next.label}</small>:null}
  </div>;
}

export type GpuMemory={available:boolean;free_gb?:number;total_gb?:number;resident_image?:{loaded:boolean};job_active?:boolean};

/** Dedicated GPU memory, refreshed while the tab is visible on a local GPU. */
export function useGpuMemory(api:Api,enabled:boolean){
  const [memory,setMemory]=useState<GpuMemory|null>(null);
  useEffect(()=>{if(!enabled)return;let alive=true;const refresh=()=>api('/api/gpu-memory').then((snapshot:GpuMemory)=>{if(alive)setMemory(snapshot);}).catch(()=>{});refresh();const timer=window.setInterval(refresh,15000);return()=>{alive=false;window.clearInterval(timer);};},[api,enabled]);
  return memory;
}

const GIB=1024**3;
/** Model weights plus about 4 GB of working memory for activations. */
export const neededGb=(model:ModelEntry)=>model.bytes/GIB+4;

/** The largest installed, smaller version of the same model family that fits in free GPU memory. */
export function smallerFit(models:ModelEntry[],selected:ModelEntry,freeGb:number){
  if(!selected.model_group)return null;
  return models.filter(m=>m.id!==selected.id&&m.kind===selected.kind&&m.family===selected.family&&m.model_group===selected.model_group&&m.installed&&m.bytes<selected.bytes&&neededGb(m)<=freeGb).sort((a,b)=>b.bytes-a.bytes)[0]||null;
}

/** Warns before submitting when the chosen model will not fit in free GPU memory, and offers a smaller installed version. */
export function VramFitHint({selected,gpu,resident}:{models:ModelEntry[];selected:ModelEntry|undefined;gpu:GpuMemory|null;onUse:(id:string)=>void;resident?:{loaded:boolean}|null}){
  if(!selected?.bytes||!gpu?.available||typeof gpu.free_gb!=='number')return null;
  if(gpu.job_active)return null;
  const need=neededGb(selected);
  if(gpu.free_gb>=need)return null;
  if((gpu.resident_image||resident)?.loaded)return <div className="vs-memory-note" role="status" title="The current free memory does not show how much will be available for this video.">An image model is in GPU memory; it is released before the video starts.</div>;
  return <div className="vs-vram" role="status"><div>
    <p>{gpu.free_gb.toFixed(1)} of {gpu.total_gb?.toFixed(1)} GB is free now. The model weights use about {(selected.bytes/GIB).toFixed(1)} GB before working memory. Output size, duration and reference inputs also affect memory use.</p>
    <small>Qwen can move part of the model to RAM when needed. This can make generation slower. Your selected model stays unchanged.</small>
  </div></div>;
}
