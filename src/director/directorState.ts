/** Pure helpers of the Director page (design 15): the page state table, the step strip, labels, estimates and the
 * shot text of a part. No React and no imports with code, so tests/director.test.mjs runs them directly. */
import type {BlockedReason,Gate,PartState,PartView,ProjectView,QaProblem,StepName,StepStatus} from './directorTypes';

export const DRAFT_KEY='qwen-director-draft-v1';

export type PanelKey='projects'|'empty'|'analysis'|'cast'|'plan'|'video';
export type MainAction='make'|'connect'|'pause'|'approve'|'run'|'build'|'unblock';
export type MainButton={label:string;action:MainAction;gate?:Gate;enabled:boolean};
export type PageState={key:string;panel:PanelKey;main:MainButton|null;formReadOnly:boolean;banner:string|null};

const GROUPS:Record<'analysis'|'cast'|'plan'|'render'|'video',StepName[]>={
  analysis:['ingest','stems','transcribe','diarize','beats','voice_traits','duet','script_write','voice_cast','tts','refs_analysis','classify','structure'],
  cast:['cast','design'],
  plan:['grid','coverage','timing','story','write','validate','fix','compose'],
  render:['render','qa','redo'],
  video:['assemble','captions','deliver'],
};
export type StripKey=keyof typeof GROUPS;
export const STRIP:StripKey[]=['analysis','cast','plan','render','video'];

export function stepGroup(step:string|null|undefined):StripKey|null{
  return (STRIP.find(key=>(GROUPS[key] as string[]).includes(step||''))??null);
}

const PANEL_OF:Record<StripKey,PanelKey>={analysis:'analysis',cast:'cast',plan:'plan',render:'plan',video:'video'};

/** The step that runs, or the first step that is not finished (the one a pause or failure stopped at). */
export function currentStep(view:ProjectView):string|null{
  if(view.activity?.step)return view.activity.step;
  const failed=view.steps.find(s=>s.state==='failed');
  if(failed)return failed.name;
  const order=STRIP.flatMap(key=>GROUPS[key]);
  const states=new Map(view.steps.map(s=>[s.name,s.state]));
  return order.find(name=>states.has(name)&&!['done','skipped'].includes(states.get(name)!))??order.filter(name=>states.has(name)).pop()??null;
}

/** A writing step whose inputs changed after the plan was written shows as pending: "plan out of date". */
export const planOutOfDate=(view:ProjectView)=>view.parts.length>0&&view.steps.some(s=>['coverage','story','write'].includes(s.name)&&s.state==='pending');

export const changedSinceFilm=(view:ProjectView)=>view.final.state==='outdated'||view.parts.some(p=>p.needs_rewrite||p.outdated);

export const BLOCKED:Record<BlockedReason,{text:string;action:string}>={
  connect_llm:{text:'Connect a language model to go on.',action:'Connect a model'},
  elevenlabs_key:{text:'Add your ElevenLabs key so the words can be read.',action:'Add the ElevenLabs key'},
  audio_tools:{text:'Voice separation is not installed.',action:'Install voice separation'},
  disk_space:{text:'There is not enough free space for the videos.',action:'Try again'},
  app_rendering_cloud:{text:'The app renders on RunPod. Director videos render on this PC.',action:'Switch to local rendering'},
};

export function pageState(view:ProjectView|null,connected:boolean|null):PageState{
  const make:MainButton=connected===false?{label:'Connect a model',action:'connect',enabled:true}:{label:'Make the video',action:'make',enabled:true};
  if(!view)return {key:connected===false?'no_model':'none',panel:'projects',main:make,formReadOnly:false,banner:null};
  const group=stepGroup(currentStep(view));
  const panel=group?PANEL_OF[group]:'analysis';
  switch(view.state){
    case 'draft':return {key:connected===false?'no_model':'draft',panel:'empty',main:make,formReadOnly:false,banner:null};
    case 'running':{
      const pause:MainButton={label:'Pause',action:'pause',enabled:true};
      if(group==='video')return {key:'running_assemble',panel:'video',main:null,formReadOnly:true,banner:null};
      if(group==='render')return {key:'running_render',panel:'plan',main:pause,formReadOnly:true,banner:null};
      if(group==='cast'||group==='plan')return {key:'running_plan',panel:'plan',main:pause,formReadOnly:true,banner:null};
      return {key:'running_analysis',panel:'analysis',main:pause,formReadOnly:true,banner:null};
    }
    case 'waiting':
      if(view.waiting_for==='review_cast')return {key:'waiting_review_cast',panel:'cast',main:{label:'Continue',action:'approve',gate:'review_cast',enabled:true},formReadOnly:false,banner:'Check who is who, then continue.'};
      if(view.waiting_for==='design_pick')return {key:'waiting_design_pick',panel:'cast',main:{label:'Continue',action:'approve',gate:'design_pick',enabled:true},formReadOnly:false,banner:'Choose a design for each character, then continue.'};
      return {key:'waiting_approve_render',panel:'plan',main:{label:'Approve and render',action:'approve',gate:'approve_render',enabled:true},formReadOnly:false,banner:null};
    case 'done':return {key:'done',panel:'video',main:{label:'Build again',action:'build',enabled:changedSinceFilm(view)},formReadOnly:false,banner:null};
    case 'paused':return {key:'paused',panel,main:{label:'Continue',action:'run',enabled:true},formReadOnly:false,banner:null};
    case 'blocked':{
      const reason=view.blocked?.reason||'connect_llm';
      return {key:'blocked',panel,main:{label:BLOCKED[reason].action,action:'unblock',enabled:true},formReadOnly:false,banner:view.blocked?.message||BLOCKED[reason].text};
    }
    case 'failed':{
      const failed=view.steps.find(s=>s.state==='failed');
      return {key:'failed',panel,main:{label:'Try again',action:'run',enabled:true},formReadOnly:false,banner:failed?.error||'The video could not be made.'};
    }
    case 'cancelled':return {key:'cancelled',panel,main:{label:'Run again',action:'run',enabled:true},formReadOnly:false,banner:null};
  }
}

export type StripItem={key:StripKey;label:string;state:'done'|'running'|'waiting'};

export function stepStrip(view:ProjectView|null):StripItem[]{
  const states=new Map((view?.steps||[]).map(s=>[s.name,s.state]));
  const running=view?.state==='running'?stepGroup(view.activity?.step):null;
  const passed=(view?.parts||[]).filter(p=>p.state==='passed').length;
  return STRIP.map(key=>{
    const present=GROUPS[key].filter(name=>states.has(name));
    const done=present.length>0&&present.every(name=>['done','skipped'].includes(states.get(name)!));
    const label=key==='render'&&view?.parts.length?`Render ${passed}/${view.parts.length}`:{analysis:'Analysis',cast:'Cast',plan:'Plan',render:'Render',video:'Video'}[key];
    return {key,label,state:running===key?'running':done?'done':'waiting'};
  });
}

const SUBSTEPS:[StepName,string][]=[['transcribe','Reading the words'],['stems','Separating voices and music'],['beats','Finding the beat'],['voice_traits','Listening to the voices'],['refs_analysis','Looking at the pictures']];

export function analysisSteps(view:ProjectView):{label:string;state:'done'|'running'|'waiting'}[]{
  const states=new Map<string,StepStatus>(view.steps.map(s=>[s.name,s.state]));
  return SUBSTEPS.filter(([name])=>states.get(name)!=='skipped').map(([name,label])=>({label,
    state:view.state==='running'&&view.activity?.step===name?'running':states.get(name)==='done'?'done':'waiting'}));
}

export function renderTime(seconds:number):string{
  const minutes=Math.max(1,Math.round(seconds/60));
  const hours=Math.floor(minutes/60);
  return hours?`about ${hours} h ${minutes%60} min of rendering`:`about ${minutes} min of rendering`;
}

export function clock(seconds:number):string{
  const whole=Math.max(0,seconds);const minutes=Math.floor(whole/60);
  return `${minutes}:${(whole-minutes*60).toFixed(1).padStart(4,'0')}`;
}

export const PART_STATE:Record<PartState,string>={waiting:'Waiting',queued:'In the queue',rendering:'Rendering',checking:'Checking',passed:'Ready',
  redo:'Rendering again',needs_you:'Needs you',failed:'Failed',cancelled:'Cancelled',filler:'Filler'};

const PROBLEM:Record<QaProblem['class'],string>={off_model:'does not look like the character',off_style:'off style',child_like:'a person looks too young',
  text_or_stamps:'readable text or stamps',graphic:'too graphic',broken:'broken picture',line_not_shown:'the sung line is not shown',
  wrong_mouth:'the wrong mouth moves',missing_planned_shot:'a planned shot is missing',no_clean_end:'no clean end'};

export function problemText(problem:QaProblem):string{
  const text=problem.detail||PROBLEM[problem.class];
  return problem.shot?`Shot ${problem.shot}: ${text}`:text;
}

/** "Use anyway" is offered only when every problem of the take is soft (design 13.3). */
export function canUseAnyway(part:PartView,take:PartView['takes'][number]):boolean{
  const qa=take.qa;if(!qa||take.status!=='succeeded'||part.state!=='needs_you')return false;
  const hard=['child_like','graphic','text_or_stamps'];
  const problems=[...qa.problems,...(qa.second_check?.problems||[])];
  return qa.severity!=='hard'&&!problems.some(p=>hard.includes(p.class));
}

/** "Shot 1: ... Cut to shot 2: ..." as one text per shot, and back. */
export function splitShots(prompt:string):string[]{
  const parts=prompt.split(/\s*(?:^|\s)(?:Shot 1:|Cut to shot \d+:)\s*/i).map(s=>s.trim());
  const shots=parts.filter((s,i)=>i>0||s);
  return shots.length?shots:[''];
}
export const joinShots=(shots:string[])=>shots.map((text,i)=>i===0?`Shot 1: ${text.trim()}`:`Cut to shot ${i+1}: ${text.trim()}`).join(' ');

/** Character tokens ({C1}) shown as names ({Kai}) in the editor, and stored back as tokens. */
export function tokensToNames(text:string,names:Record<string,string>):string{
  return text.replace(/\{(C\d+)\}/g,(whole,id)=>names[id]?`{${names[id]}}`:whole);
}
export function namesToTokens(text:string,names:Record<string,string>):string{
  const byName=new Map(Object.entries(names).map(([id,name])=>[name,id]));
  return text.replace(/\{([^{}]+)\}/g,(whole,name)=>byName.has(name)?`{${byName.get(name)}}`:whole);
}

/** A cache key for the preview and the final video that changes only when their picture can change (a take finished,
 * another take chosen, the video joined again), so a player is not reloaded by every other change of the project. */
export function mediaKey(view:ProjectView):string{
  const takes=view.parts.map(p=>`${p.takes.filter(t=>t.status==='succeeded').length}.${p.takes.find(t=>t.chosen)?.take??0}`).join('-');
  return `${takes}_${view.final.state}_${view.final.frames??0}`;
}

export const pollDelay=(view:ProjectView|null)=>view?.state==='running'?1500:10000;

export function partsText(parts:number[]):string{
  const sorted=[...new Set(parts)].sort((a,b)=>a-b);
  if(sorted.length===1)return `part ${sorted[0]}`;
  const run=sorted.every((n,i)=>i===0||n===sorted[i-1]+1);
  return run?`parts ${sorted[0]} to ${sorted[sorted.length-1]}`:`parts ${sorted.slice(0,-1).join(', ')} and ${sorted[sorted.length-1]}`;
}

export const AUDIO_SOURCES:[string,string][]=[['mix','Song'],['music','Music only'],['vocals','Vocals'],['silence','Silence']];

export function sizeText(bytes:number):string{
  return bytes>=1e9?`${(bytes/1e9).toFixed(1)} GB`:`${Math.max(1,Math.round(bytes/1e6))} MB`;
}
