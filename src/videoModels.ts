import type {ModelEntry} from './ModelSettings';

/** The three video pages that create video with a diffusion model (Upscale is separate). */
export type VideoTask='create'|'references'|'video-to-video';

export const isLtx=(m?:ModelEntry)=>m?.family==='ltx25'||m?.family==='ltx25-msr';
export const isRef2va=(m?:ModelEntry)=>m?.kind==='reference-video'&&m?.family==='minimax-h3-ref2va';
export const isWanAnimate=(m?:ModelEntry)=>m?.kind==='reference-video'&&m?.family==='wan-animate2';
export const isScail=(m?:ModelEntry)=>m?.kind==='reference-video'&&m?.family==='scail2';
// Models of the Motion transfer workflow.
export const isMotion=(m?:ModelEntry)=>isWanAnimate(m)||isScail(m);
export const isBernini=(m?:ModelEntry)=>m?.kind==='reference-video'&&m?.family==='bernini-r';

/** Which pages can run a model. LTX 2.5 transformers run Create video without the MSR LoRA and
 * Reference images with it; MiniMax H3 Ref2VA runs Video to video and reference images only. */
export function videoTasks(m:ModelEntry):VideoTask[]{
  if(['video','multi-reference'].includes(m.kind)&&isLtx(m))return ['create','references'];
  if(m.kind==='video')return ['create'];
  if(isRef2va(m))return m.modes?.includes('text')?['create','video-to-video','references']:['video-to-video','references'];
  if(isMotion(m)||isBernini(m))return ['video-to-video'];
  return [];
}

export const familyLabel=(m:ModelEntry)=>isLtx(m)?'LTX 2.5':m.family==='fasth3'?'FastH3':m.family==='minimax-h3'?'MiniMax H3':isRef2va(m)?'MiniMax H3 Ref2VA':isWanAnimate(m)?'Wan Animate 2':isScail(m)?'SCAIL-2':isBernini(m)?'Bernini-R':m.family||'Other';

/** Short capability list for the "Supports:" hint. */
export function supports(m:ModelEntry):string[]{
  if(isLtx(m))return ['text','first frame','last frame','reference images','voices'];
  if(isRef2va(m))return [...(m.modes?.includes('text')?['text']:[]),...(m.modes?.includes('image')?['first frame','last frame']:[]),'source video','reference images','voices'];
  if(isMotion(m))return ['source video','character picture'];
  if(isBernini(m))return ['source video','reference pictures'];
  if(m.family==='fasth3')return ['text'];
  if(m.family==='minimax-h3')return ['text','first frame','last frame'];
  return [];
}

/** Input modes for Create video. */
export const createModes=(m?:ModelEntry)=>!m?[]:isLtx(m)?(m.modes||['text','image']):(m.modes||[]);

export function videoModelsFor(models:ModelEntry[]|undefined,task:VideoTask){
  return (models||[]).filter(m=>videoTasks(m).includes(task));
}

/** A model title as the lists show it: without pictographs, and with a precision at its end in capitals (int8 is shown as INT8). */
export const modelLabel=(title:string)=>{
  if(!title)return title;
  const parts=title.replace(/[\p{Extended_Pictographic}\u{FE0F}\u{200D}]/gu,'').split(' · ').map(part=>part.replace(/\s+/g,' ').trim()).filter(Boolean);
  const last=parts.length-1;
  if(last>0&&/^(nvfp4|mxfp8|fp8(_scaled)?|bf16|fp16|fp32|int[2-8])$/i.test(parts[last]))parts[last]=parts[last].toUpperCase();
  return parts.join(' · ')||title;
};

/** Model title for a page: the LTX files are shared, so "MSR V2" only names them on Reference images. */
export const pageTitle=(m:ModelEntry,task:VideoTask)=>modelLabel(task==='create'&&m.family==='ltx25-msr'?m.title.replace(/\s*MSR V2/,''):m.title);

/** A model or generation mode added to the catalog in the last 30 days. */
export const isNew=(m?:{added_on?:string}|null)=>!!m?.added_on&&Date.now()-Date.parse(m.added_on)<30*864e5;
export const newMark=(m?:{added_on?:string}|null)=>isNew(m)?' 🟩 New':'';

/** A step-distilled model (Turbo merged in, or trained for a few steps): listed apart from the standard ones. */
export const isTurbo=(m:ModelEntry)=>m.generation_defaults?.quality==='turbo'||m.family==='fasth3'||(m.family||'').endsWith('-turbo')||
  /\b(turbo|\d+-step|few-?step)\b/i.test(m.title);

/** Models grouped by family, the turbo ones in their own group after the standard ones of the family, in catalog
 * order, for <optgroup>. `first` puts the page's main family on top. */
export function groupByFamily(models:ModelEntry[],first?:string){
  const groups=new Map<string,ModelEntry[]>(),families:string[]=[];
  for(const m of models){
    const family=familyLabel(m),key=isTurbo(m)?`${family} · Turbo`:family;
    if(!families.includes(family))families.push(family);
    groups.set(key,[...(groups.get(key)||[]),m]);
  }
  // Installed models first in each group; the catalog order stays inside each half.
  for(const [key,items] of groups)groups.set(key,[...items.filter(m=>m.ready),...items.filter(m=>!m.ready)]);
  const family=(key:string)=>key.replace(/ · Turbo$/,'');
  const rank=(key:string)=>(family(key)===first?-1:families.indexOf(family(key)))*2+Number(key!==family(key));
  return Array.from(groups.entries()).sort(([a],[b])=>rank(a)-rank(b));
}

// Frame counts at 24 fps. MiniMax H3 uses 17n+5 frames, LTX 2.5 uses 8n+1 frames.
// MiniMax H3 is trained on about 124 to 362 frames (Comfy native H3 tutorial); 360 Orbit keeps its own 73.
/** The lengths a page offers for a model: the frame grid (offset + step*n), the shortest and longest length, the
 * longest single pass, and the frames a later part renders again (a longer video is made in parts:
 * backend/long_create.py, backend/ltx_worker.py). */
export type FrameRange={step:number;offset:number;min:number;max:number;pass:number;overlap:number};
/** Text and Image to video. Only a model that makes image to video can go past one pass. */
export const createRange=(m?:ModelEntry):FrameRange=>{const ltx=isLtx(m),pass=m?.generation_defaults?.max_frames||(ltx?361:362),long=!!m&&createModes(m).includes('image');
  return ltx?{step:8,offset:1,min:49,max:long?1441:pass,pass,overlap:1}:{step:17,offset:5,min:124,max:long?1450:pass,pass,overlap:1};};
/** Character reference. MiniMax H3 Ref2VA continues a part from the last 5 frames of the part before. */
export const referenceRange=(m?:ModelEntry):FrameRange=>isRef2va(m)?{step:17,offset:5,min:73,max:1450,pass:362,overlap:5}:{step:8,offset:1,min:73,max:361,pass:361,overlap:1};
/** The frame count on the model's grid nearest to `frames`, inside the range (or up to `limit`). */
export const snapFrames=(frames:number,r:FrameRange,limit=r.max)=>Math.min(limit-(limit-r.offset)%r.step,Math.max(r.min,r.offset+r.step*Math.round((frames-r.offset)/r.step)));
export const validFrames=(frames:number,r:FrameRange,limit=r.max)=>frames>=r.min&&frames<=limit&&(frames-r.offset)%r.step===0;
export const partCount=(frames:number,r:FrameRange)=>frames>r.pass?Math.ceil((frames-r.overlap)/(r.pass-r.overlap)):1;
/** The longest video a followed audio can ask for: the longest MiniMax H3 length (17n+5) within ten minutes,
 * which is also what the server allows (backend/common.py, backend/ltx_settings.py). */
export const AUDIO_FRAMES_LIMIT=14387;
/** The frame count on the model's grid that holds an audio of `seconds`. A longer audio gets the longest length on
 * that grid within the limit. */
export const framesForAudio=(seconds:number,r:FrameRange)=>Math.min(AUDIO_FRAMES_LIMIT-(AUDIO_FRAMES_LIMIT-r.offset)%r.step,Math.max(r.min,r.offset+r.step*Math.ceil((Math.ceil(seconds*24)-r.offset)/r.step)));
/** Whether a job put back into the form follows its audio ("Video as long as the audio"). A job saved without the
 * choice keeps its own length, unless that length is past the slider, which only a followed audio gives. */
export const restoredAudioLength=(request:{audio_length?:boolean|null;audio_guide?:string|null;frames?:number},r:FrameRange):boolean=>request.audio_length??(!request.audio_guide||(request.frames??0)>r.max);

/** Create video size rule for one model and input mode. LTX text and first-frame video runs a half-size
 * pass and a 2x refinement pass (multiples of 64); LTX first and last frame is one full-size pass. */
export function createSizeRule(m:ModelEntry|undefined,lastFrame:boolean){
  if(isLtx(m))return lastFrame?{step:32,maxSide:1536,maxPixels:1024*1024}:{step:64,maxSide:1536,maxPixels:1536*1024};
  return {step:32,maxSide:1344,maxPixels:1344*768};
}
export const sizeFits=(width:number,height:number,rule:{step:number;maxSide:number;maxPixels:number})=>width>=256&&height>=256&&width<=rule.maxSide&&height<=rule.maxSide&&width%rule.step===0&&height%rule.step===0&&width*height<=rule.maxPixels&&width/height>=0.25&&width/height<=4;

/** The closest valid size with the same aspect ratio. */
export function fitSize(width:number,height:number,rule:{step:number;maxSide:number;maxPixels:number}){
  const ratio=width/height;let w=width,h=height;
  const scale=Math.min(1,rule.maxSide/w,rule.maxSide/h,Math.sqrt(rule.maxPixels/(w*h)));
  w=Math.max(256,Math.round(w*scale/rule.step)*rule.step);h=Math.max(256,Math.round(h*scale/rule.step)*rule.step);
  while(w*h>rule.maxPixels||w>rule.maxSide||h>rule.maxSide){if(w/h>=ratio&&w>256)w-=rule.step;else h-=rule.step;}
  return {width:w,height:h};
}
