import type {SavedJob} from './JobQueue';

/** Worker stages of a part while it is sampled, and the stages after that: decode, then checks and save. Every other
 *  stage of a part comes before its sampling, so a stage this list does not know never counts as work done. */
const SAMPLING=['generating','upscaling_latent'];
const DECODING=['releasing_model','loading_video_decoder','loading_decoder_gpu','loading_audio_decoder','loading_audio_decoder_gpu','decoding','decoding_audio'];
const CLOSING=['checking_part','saving_part','saving','muxing_audio','downloading','complete'];
const after=(stage:string)=>DECODING.includes(stage)||CLOSING.includes(stage);

type Stage={stage:string;started_at:number;part?:number|null};
const stages=(job:SavedJob):Stage[]=>Array.isArray(job.stage_history)?job.stage_history:[];

export type PartView={
  /** The part the card is on: the part that is made now, or the next one to make while parts are prepared. */
  part:number;parts:number;saved:number;
  /** The part that is prepared now; 0 outside a preparation. */
  preparing:number;
  /** 0 before the part is sampled, 1 while it is sampled, 2 after. */
  state:0|1|2;
  label:string;
  /** How much of the part is done, 0 to .95: a part counts whole only when it is saved. */
  inPart:number;
  /** Parts of work left, the current one by what is left of it. Parts kept as they are take no time and do not count. */
  left:number;
};

/** A long video that runs in parts and has reached them. */
export const inParts=(job:SavedJob)=>['reference-video','video','multi-reference'].includes(job.kind||'')&&job.total_parts>1&&!!(job.part||job.parts_phase==='prepare');

export function partView(job:SavedJob):PartView{
  const parts=Number(job.total_parts)||1,saved=Math.min(parts,Number(job.parts_saved)||0);
  const wanted:number[]=Array.isArray(job.parts_to_generate)?job.parts_to_generate:[];
  const preparing=job.parts_phase==='prepare'?Number(job.preparing_part)||Number(job.part)||0:0;
  // While parts are prepared, job.part is the part that is prepared (several in a row, then back to the first).
  const part=Math.max(1,Math.min(parts,preparing?wanted.find(n=>n>saved)??saved+1:Number(job.part)||1));
  // Text / Image to video and Character reference set the next part before its first stage, so for a moment the job
  // still has the last decode stage of the part before: a decode stage counts only after this part was sampled.
  const sampled=stages(job).some(item=>item.part===part&&SAMPLING.includes(item.stage));
  const state=preparing?0:SAMPLING.includes(job.stage)?1:CLOSING.includes(job.stage)||DECODING.includes(job.stage)&&sampled?2:0;
  // A part of several shots counts its steps over all of them, so the decode of its first shot is not the whole part.
  const step=Number(job.step)||0,steps=Number(job.total_steps)||0,share=steps>0?Math.min(1,step/steps):state===2?1:0;
  const inPart=part<=saved?0:state===1?.85*share:state===2?(job.stage==='saving_part'?.95:.85*share):0;
  const todo=wanted.length?wanted.filter(n=>n>saved).length:parts-saved;
  const left=Math.max(0,todo-(part>saved&&(!wanted.length||wanted.includes(part))?inPart:0));
  const label=saved>=parts?'Saving the video':preparing&&preparing!==part?`Getting part ${preparing} ready`:state===0?'Getting this part ready':state===1?'Generating':'Finishing this part';
  return {part,parts,saved,preparing,state,label,inPart,left};
}

/** Seconds the part has been on the side of its sampling it is on now. The worker's short stages (a load, a move to
 *  the GPU) follow each other inside one side, and each restarts stage_started_at. */
export function partStateSeconds(job:SavedJob,view:PartView,nowSeconds:number){
  let start=Number(job.stage_started_at)||0;
  if(!start)return 0;
  if(view.state!==1&&view.saved<view.parts){
    const history=stages(job);
    for(let i=history.length-1;i>=0;i--){
      // A preparation covers several parts; outside it the count stops at the first stage of the part.
      if(after(history[i].stage)!==(view.state===2)||(!view.preparing&&history[i].part!==view.part))break;
      start=history[i].started_at;
    }
  }
  return Math.max(0,nowSeconds-start);
}

/** Start and end of every part, in seconds of the clip. `edges` are the planned frame borders. The worker moves a
 *  border to a cut of the source video, so the times it reports for a part replace the planned ones. */
export function partRanges(job:SavedJob,edges:number[],frames:number):number[][]{
  const parts=Number(job.total_parts)||1,saved=Number(job.parts_saved)||0;
  if(Array.isArray(job.part_ranges)&&job.part_ranges.length===parts)return job.part_ranges;
  const ranges=Array.from({length:parts},(_,i)=>[(edges[i]??0)/24,(edges[i+1]??frames)/24]);
  for(const item of Array.isArray(job.parts)?job.parts:[])if(ranges[item.index-1]&&item.end_seconds>item.start_seconds)ranges[item.index-1]=[item.start_seconds,item.end_seconds];
  // part_start_seconds belongs to the part that is generated. During a preparation job.part is the prepared part,
  // which is the generated one only when a part is prepared again for another try.
  const again=job.part_retry?.part===job.part&&saved<job.part;
  if(job.part&&ranges[job.part-1]&&job.part_start_seconds!=null&&job.part_end_seconds!=null&&(job.parts_phase!=='prepare'||again)){
    const clipStart=Number(job.request?.source_start_seconds)||0;
    ranges[job.part-1]=[job.part_start_seconds-clipStart,job.part_end_seconds-clipStart];
  }
  return ranges;
}

/** Why the current part is made again, while it is; '' otherwise. The worker keeps part_retry after the part is saved. */
export function partRetryNote(job:SavedJob,view:PartView){
  const retry=job.part_retry;
  if(!retry||retry.part!==view.part||view.saved>=retry.part||job.stage==='saving_part')return '';
  const lag=Number(retry.timing_lag)||0;
  const why=!retry.face_kept?'the face did not come out right':retry.scene_kept===false?'the background changed'
    :retry.timing_kept===false?`it ran ${Math.abs(lag)} frames ${lag<0?'behind':'ahead of'} the source video`:'';
  return `Part ${view.part} is being made again${retry.attempt>2?`, try ${retry.attempt}`:''}${why?`: ${why}`:''}.`;
}
