import {AudioGuide} from './AudioGuide';
import {ImageUse,type ImageUseChoice} from './ImageUse';
import {ModelDefaultsScope,bindSettings} from './ModelDefaults';
import {useImageDestination} from './UseImageAs';
import {SettingLabel,ResetButton} from './SettingLabel';
import {VideoImageLibrary,type VideoLibraryData} from './VideoImageLibrary';
import {VideoSizePresets} from './VideoSizePresets';
import {VideoModelSettings,createSampling,extraModes,modeLabel} from './VideoModelSettings';
import {FilePicker} from './FilePicker';
import {CaptureButton,useFileDrop} from './MediaCapture';
import {PromptInput} from './PromptInput';
import {imageMentionOptions} from './promptMentions';
import {useQueuedVideo} from './useQueuedVideo';
import {VideoOutput} from './VideoOutput';
import {type SendVideo} from './SendVideoTo';
import {VramFitHint,useGpuMemory} from './VideoProgress';
import './video-studio.css';
import {PromptHistory,rememberPrompt} from './PromptHistory';
import {LoraStack,enabledLoras,type LoraChoice} from './LoraStack';
import {compatibleLoras} from './loraChoices';
import {useEffect,useRef,useState} from 'react';
import type {Api,ModelState} from './ModelSettings';
import type {SavedJob} from './JobQueue';
import {AUDIO_FRAMES_LIMIT,createRange,framesForAudio,createModes,createSizeRule,fitSize,groupByFamily,isLtx,newMark,pageTitle,restoredAudioLength,sizeFits,snapFrames,supports,validFrames,videoModelsFor} from './videoModels';
import {DurationField} from './DurationField';
import {useLastSeed} from './lastSeed';
import {videoSeconds} from './duration';
import {KieForm,KieOptions,useKieCatalog,useKieChoice,type KieShared} from './KieForm';

type InputImage={id:string;name:string;url:string};
type VideoParams={model_id:string;prompt:string;mode:'text'|'image';first_frame:string|null;last_frame:string|null;width:number;height:number;frames:number;seed:number;randomize_seed:boolean;quality:string;steps:number|null;settings_schema?:number;audio:boolean;audio_guide?:string|null;audio_length?:boolean;enhance:boolean;output_dir:string;loras:LoraChoice[]};
export type VideoJob=SavedJob&{request:VideoParams};
const initial:VideoParams={model_id:'fasth3-q4_k_m',prompt:'',mode:'text',first_frame:null,last_frame:null,width:1344,height:768,frames:124,seed:0,randomize_seed:true,quality:'standard',steps:null,settings_schema:2,audio:true,enhance:false,output_dir:'',loras:[]};
function loadDraft():VideoParams{try{const saved=JSON.parse(localStorage.getItem('qwen-video-draft')||'{}');return {...initial,...saved,steps:saved.settings_schema===2?saved.steps:null,settings_schema:2,randomize_seed:true};}catch{return initial;}}
const inputFor=(id:string):InputImage=>({id,name:id,url:id.startsWith('example:')?`/examples/${id.slice(8)}`:`/api/uploads/${id}`});
const h3Sizes=[[1344,768],[768,1344],[768,768],[1024,768],[768,1024],[768,448],[448,768]] as const;
// LTX 2.5 sizes are multiples of 64: the official workflow generates at half size, then doubles it.
const ltxSizes=[[1280,704],[704,1280],[1536,832],[832,1536],[1024,576],[576,1024],[1024,1024],[768,768],[768,448],[448,768]] as const;

export function VideoTab({kie,library,api,onSendVideo,models,modelId,onModel,onBusy,queueActive,onQueued,restoreRequest,openSettings,visible,addLora,modeChoice,onMode,onImageUse}:{library:VideoLibraryData;onImageUse?:(choice:ImageUseChoice)=>void;addLora?:{id:string;key:number}|null;modeChoice?:{mode:'text'|'image';key:number}|null;onMode?:(mode:'text'|'image')=>void;api:Api;onSendVideo:SendVideo;models:ModelState|null;modelId:string;onModel:(id:string)=>void;onBusy:(busy:boolean)=>void;queueActive:boolean;onQueued:()=>void;restoreRequest:{job:SavedJob;key:number}|null;openSettings:()=>void;visible:boolean;kie:KieShared}){
  const [params,setParams]=useState<VideoParams>(()=>({...loadDraft(),...(modeChoice?{mode:modeChoice.mode}:{})}));
  const modeApplied=useRef(modeChoice?.key??null),modeModel=useRef<number|null>(null);
  const addedLora=useRef<number|null>(null);
  useEffect(()=>{if(!addLora||!models||addedLora.current===addLora.key)return;const lora=models.models.find(m=>m.id===addLora.id);if(!lora)return;
    const options=videoModelsFor(models.models,'create').filter(m=>lora.families?.includes(m.family||''));
    const fitting=options.find(m=>m.id===modelId)||options.find(m=>m.ready)||options[0];if(!fitting)return;
    addedLora.current=addLora.key;onModel(fitting.id);
    setParams(p=>{const selected=compatibleLoras(p.loras,models.models,fitting.family||'');return {...p,loras:selected.some(l=>l.id===lora.id)?selected:[...selected,{id:lora.id,strength:lora.default_strength??1}]};});
  },[addLora,models,modelId]);
  const [first,setFirst]=useState<InputImage|null>(()=>params.first_frame?inputFor(params.first_frame):null);const [last,setLast]=useState<InputImage|null>(()=>params.last_frame?inputFor(params.last_frame):null);
  useImageDestination('first',image=>{if(chosen&&!createModes(chosen).includes('image')){if(!imageModel)throw new Error('No image-to-video model is available.');onModel(imageModel.id);}setFirst(image);setParams(p=>({...p,mode:'image'}));});
  useImageDestination('last',image=>{if(chosen&&!createModes(chosen).includes('image')){if(!imageModel)throw new Error('No image-to-video model is available.');onModel(imageModel.id);}setLast(image);setParams(p=>({...p,mode:'image'}));});
  const sizedFirst=useRef(params.first_frame);
  useEffect(()=>{if(!first)sizedFirst.current=null;},[first]);
  const [job,setJob]=useState<VideoJob|null>(null);const [result,setResult]=useState<VideoJob|null>(null);const [history,setHistory]=useState<VideoJob[]>([]);useLastSeed(history,seed=>setParams(p=>p.randomize_seed&&p.seed!==seed?{...p,seed}:p));
  const [pollId,setPollId]=useState<string|null>(null);const [submitting,setSubmitting]=useState(false);const [uploading,setUploading]=useState(false);
  const [error,setError]=useState('');const [notice,setNotice]=useState('');const [clock,setClock]=useState(Date.now());
  const [preview,setPreview]=useState<InputImage|null>(null);const previewDialog=useRef<HTMLDialogElement>(null);
  const promptInput=useRef<HTMLTextAreaElement>(null);
  const busy=!!pollId;const locked=submitting||uploading;
  const videoLoras=(models?.models||[]).filter(m=>m.kind==='video-lora');
  const gpu=useGpuMemory(api,visible&&!models?.remote&&!busy);
  const createModels=videoModelsFor(models?.models,'create');
  // A Kie.ai model chosen for Text to video or Image to video shows its own form in place of this page.
  const kieModels=useKieCatalog(api);const [kieText,setKieText]=useKieChoice('text'),[kieImage,setKieImage]=useKieChoice('image');
  const setKie=params.mode==='image'?setKieImage:setKieText;
  const kieModel=kieModels.find(m=>m.id===(params.mode==='image'?kieImage:kieText)&&m.pages.includes(params.mode));
  const chosen=createModels.find(m=>m.id===modelId);const ltx=isLtx(chosen);const fast=chosen?.family==='fasth3';const turbo=params.quality==='turbo'&&!fast&&!ltx;
  const lastFrame=params.mode==='image'&&!!last;const sizeRule=createSizeRule(chosen,lastFrame);const sizeOk=sizeFits(params.width,params.height,sizeRule);
  const [audioSeconds,setAudioSeconds]=useState<number|null>(null);
  const frameRange=createRange(chosen);const usesOwnAudio=!!params.audio_guide;const followsAudio=usesOwnAudio&&params.audio_length!==false&&!!audioSeconds;const sizes=ltx?ltxSizes.filter(([w,h])=>sizeFits(w,h,sizeRule)):h3Sizes;
  // The video is as long as the user's audio while that choice is on.
  // The video is as long as the user's audio; without it the length goes back inside the model's range.
  // It waits for the model list (a saved length is checked against its own model, not a placeholder range) and
  // checks again when the length is set from outside the Duration field (a saved default, Reuse settings).
  useEffect(()=>{if(!chosen)return;setParams(p=>{const frames=followsAudio&&audioSeconds?(createModes(chosen).includes('image')?framesForAudio(audioSeconds,frameRange):snapFrames(framesForAudio(audioSeconds,frameRange),frameRange)):snapFrames(p.frames,frameRange);return p.frames===frames?p:{...p,frames};});},[chosen?.id,followsAudio,audioSeconds,params.frames,frameRange.step,frameRange.min,frameRange.max]);
  // Official LTX 2.5: 8 distilled steps, plus 3 refinement steps after the 2x upscale (none with a last frame).
  const sampling=createSampling(chosen,params.quality);const defaultSteps=sampling.steps;
  const steps=ltx?(lastFrame?8:11):fast?8:params.steps??defaultSteps;
  const incompatibleInput=params.mode==='image'&&!!chosen&&!createModes(chosen).includes('image');
  const imageModel=createModels.find(m=>m.ready&&createModes(m).includes('image'))||createModels.find(m=>createModes(m).includes('image'));
  const needed=ltx?[modelId,...(chosen?.dependencies||[]).filter(id=>id!=='ltx25-msr-v2'),...(lastFrame?[]:['ltx25-spatial-upscaler'])]:[modelId,...(chosen?.dependencies||[]),...(sampling.lora_id?[sampling.lora_id]:[])];
  const ready=!incompatibleInput&&sizeOk&&validFrames(params.frames,frameRange,followsAudio?AUDIO_FRAMES_LIMIT:frameRange.max)&&(models?.remote?!!chosen?.ready:!!chosen);
  const previousModel=useRef(modelId);
  // Keep a model this page cannot run from staying selected (for example from an old draft).
  useEffect(()=>{if(models&&createModels.length&&!chosen)onModel((createModels.find(m=>m.ready)||createModels[0]).id);},[models,modelId]);
  // Selecting a model applies its own rules and defaults: frame grid, size multiple, input modes and steps.
  useEffect(()=>{if(!chosen)return;const switched=previousModel.current!==chosen.id;previousModel.current=chosen.id;setParams(p=>{const next={...p};const range=createRange(chosen);if(!validFrames(p.frames,range,p.audio_guide&&p.audio_length!==false?AUDIO_FRAMES_LIMIT:range.max))next.frames=snapFrames(p.frames,range);if(!createModes(chosen).includes(p.mode))next.mode='text';const rule=createSizeRule(chosen,next.mode==='image'&&!!last);if(!sizeFits(p.width,p.height,rule))Object.assign(next,fitSize(p.width,p.height,rule));if(switched){next.steps=null;next.quality='standard';if(isLtx(chosen)||chosen.family==='fasth3')next.quality='standard';}return next;});},[chosen?.id,last?.id]);
  // The page was opened as Image to video or as Text to video. Image to video needs a model that takes a first
  // frame: a model that does not is replaced, the same as when a picture is sent here as a first frame.
  useEffect(()=>{if(!modeChoice)return;
    if(modeApplied.current!==modeChoice.key){modeApplied.current=modeChoice.key;setParams(p=>({...p,mode:modeChoice.mode}));setError('');}
    if(modeChoice.mode==='image'&&chosen&&modeModel.current!==modeChoice.key){modeModel.current=modeChoice.key;if(!createModes(chosen).includes('image')&&imageModel){onModel(imageModel.id);setParams(p=>({...p,mode:'image'}));}}
  },[modeChoice,chosen?.id]);
  useEffect(()=>{onMode?.(params.mode);},[params.mode]);
  const change=<K extends keyof VideoParams>(key:K,value:VideoParams[K])=>setParams(p=>({...p,[key]:value}));
  function fitFirstImage(image:InputImage,width:number,height:number){
    if(sizedFirst.current===image.id||!width||!height)return;
    sizedFirst.current=image.id;const ratio=width/height,short=ltx?704:768;
    const fitted=fitSize(ratio>=1?short*ratio:short,ratio>=1?short:short/ratio,createSizeRule(chosen,!!last));
    setParams(p=>({...p,...fitted}));
  }
  function restore(current:VideoJob|SavedJob){sizedFirst.current=current.request.first_frame||null;previousModel.current=current.request.model_id;setParams({...initial,...current.request,audio_length:restoredAudioLength(current.request,createRange(createModels.find(m=>m.id===current.request.model_id))),steps:current.request.steps_mode==='model'?null:current.request.steps??null,seed:current.seed,randomize_seed:true});onModel(current.request.model_id);setFirst(current.request.first_frame?inputFor(current.request.first_frame):null);setLast(current.request.last_frame?inputFor(current.request.last_frame):null);}
  useQueuedVideo(api,'video',pollId,current=>{setJob({...current,request:{...initial,...current.request}});setPollId(current.id);});
  useEffect(()=>{if(restoreRequest){restore(restoreRequest.job);if(restoreRequest.job.status==='succeeded')setResult({...restoreRequest.job,kind:'video',request:{...initial,...restoreRequest.job.request}});setError('');setNotice('Original prompt, input images, seed and settings loaded.');}},[restoreRequest]);
  useEffect(()=>{onBusy(busy);return()=>onBusy(false);},[busy,onBusy]);
  useEffect(()=>{localStorage.setItem('qwen-video-draft',JSON.stringify({...params,model_id:modelId,first_frame:first?.id||null,last_frame:last?.id||null}));},[params,modelId,first,last]);
  useEffect(()=>{let alive=true;(async()=>{try{const [cfg,old]=await Promise.all([api('/api/config'),api('/api/history?kind=video')]);if(!alive)return;setHistory(old.filter((j:SavedJob)=>j.request.workflow!=='orbit'));setResult(old.find((j:SavedJob)=>j.request.workflow!=='orbit')||null);setParams(p=>({...p,output_dir:p.output_dir||cfg.video_output_dir}));if(cfg.active_job){const active=await api(`/api/jobs/${cfg.active_job}`);if(alive&&active.kind==='video'&&active.request.workflow!=='orbit'){setJob(active);setPollId(active.id);}}}catch(e){if(alive)setError((e as Error).message);}})();return()=>{alive=false;};},[api]);
  useEffect(()=>{if(!pollId)return;let alive=true;let timer:number;async function poll(){try{const current=await api(`/api/jobs/${pollId}`);if(!alive)return;setJob(current);setNotice('');if(['succeeded','failed','cancelled'].includes(current.status)){setPollId(null);if(current.status==='succeeded'){setResult(current);setHistory((await api('/api/history?kind=video')).filter((j:SavedJob)=>j.request.workflow!=='orbit'));setError('');}else if(current.status==='failed')setError(current.message);return;}}catch{if(alive)setNotice('Reconnecting to Qwen…');}if(alive)timer=window.setTimeout(poll,1200);}poll();return()=>{alive=false;clearTimeout(timer);};},[pollId,api]);
  useEffect(()=>{if(!busy)return;const timer=setInterval(()=>setClock(Date.now()),1000);return()=>clearInterval(timer);},[busy]);
  useEffect(()=>{if(preview)previewDialog.current?.showModal();else previewDialog.current?.close();},[preview]);
  async function upload(file:File|undefined,slot:'first'|'last'){if(!file||locked)return;setUploading(true);setError('');try{const body=new FormData();body.append('files',file);const [image]=await api('/api/uploads',{method:'POST',body});(slot==='first'?setFirst:setLast)(image);if(slot==='first'){const ratio=image.width/image.height;const short=ltx?704:768;const fitted=fitSize(ratio>=1?short*ratio:short,ratio>=1?short:short/ratio,createSizeRule(chosen,!!last));setParams(p=>({...p,...fitted}));}}catch(e){setError((e as Error).message);}finally{setUploading(false);}}
  const drops={first:useFileDrop(files=>void upload(files[0],'first'),locked),last:useFileDrop(files=>void upload(files[0],'last'),locked)};
  function chooseMode(mode:'text'|'image'){if(locked)return;change('mode',mode);setError('');}
  async function generate(text?:string){const prompt=text??params.prompt;if(locked)return;if(!ready){setError('Check the model, input mode and connection settings.');return;}if(!prompt.trim()){setError('Enter a prompt first.');promptInput.current?.focus();return;}if(params.mode==='image'&&!first){setError('Add a first frame for image-to-video.');return;}setSubmitting(true);setError('');setNotice('');try{const created=await api('/api/video/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...params,audio_guide:params.audio_guide??null,quality:chosen?.family==='minimax-h3-ref2va'?(sampling.quality||chosen.generation_defaults?.quality):params.quality,prompt,enhance:false,loras:enabledLoras(params.loras,videoLoras,chosen?.family||''),model_id:modelId,first_frame:params.mode==='image'?first?.id||null:null,last_frame:params.mode==='image'?last?.id||null:null})});rememberPrompt('video',prompt);if(!pollId){setJob(created);setPollId(created.id);}setNotice('Added to queue. You can keep editing and send another request.');onQueued();}catch(e){setError((e as Error).message);}finally{setSubmitting(false);}}
  const elapsed=job?.started_at?Math.max(0,Math.round(((job.finished_at?job.finished_at*1000:clock)-job.started_at*1000)/1000)):0;
  const frameMentions=params.mode==='image'?imageMentionOptions([first,last],library.people,image=>first?setLast(image):setFirst(image),2).map(option=>({...option,tag:option.tag==='@Image1'?'@FirstFrame':'@LastFrame',detail:option.choose?option.detail:option.tag==='@Image1'?'First frame':'Last frame'})):[];
  function slot(label:string,value:InputImage|null,which:'first'|'last'){
    return <div className="video-frame-slot"><div className="section-heading"><label>{label}</label>{value?<button className="icon-button" disabled={locked} onClick={()=>which==='first'?setFirst(null):setLast(null)} aria-label={`Remove ${label.toLowerCase()}`}><span className="vs-glyph" aria-hidden="true">×</span></button>:null}</div><div className={`video-frame-box drop-target${drops[which].dragging?' dragging':''}`} {...drops[which].bind}>{value?<button className="video-frame-preview" onClick={()=>setPreview(value)} aria-label={`Preview ${label.toLowerCase()}`}><img src={value.url} alt={label} onLoad={event=>{if(which==='first')fitFirstImage(value,event.currentTarget.naturalWidth,event.currentTarget.naturalHeight);}}/></button>:<FilePicker className="video-add-frame" disabled={locked} label={`Add ${label.toLowerCase()}`} onFiles={files=>upload(files[0],which)}><span className="vs-glyph vs-glyph-large" aria-hidden="true">+</span><span>Add image</span><small>{which==='first'?'JPG, PNG, WebP or HEIC':'Optional. Let the model create the ending, or add an image.'}</small></FilePicker>}</div>{value?<FilePicker className="text-button" disabled={locked} label={`Replace ${label.toLowerCase()}`} onFiles={files=>upload(files[0],which)}>Replace image</FilePicker>:null}<VideoImageLibrary api={api} library={library} value={value} label={`Library or People for ${label.toLowerCase()}`} disabled={locked} onChoose={image=>which==='first'?setFirst(image):setLast(image)} onUpload={files=>upload(files[0],which)}/><CaptureButton kind="photo" disabled={locked} onFile={file=>void upload(file,which)}/></div>;
  }
  const localOptions=groupByFamily(createModels.filter(m=>m.id===modelId||createModes(m).includes(params.mode))).map(([family,items])=><optgroup key={family} label={family}>{items.map(m=><option key={m.id} value={m.id}>{pageTitle(m,'create')}{newMark(m)}{m.ready?'':' · download needed'}</option>)}</optgroup>);
  const summary=`${params.width} × ${params.height} · ${videoSeconds(params.frames/24)} · ${steps} steps`;
  const savedBindings=bindSettings({...params,steps:params.steps??defaultSteps},patch=>setParams(p=>({...p,...patch})),{"Duration": "frames", "Seed": ["seed", "randomize_seed"], "Random seed": ["seed", "randomize_seed"], "Generate audio": "audio", "Generation mode": ["quality", "steps"], "Output folder": "output_dir", "Width": "width", "Height": "height", "Steps": "steps", "Size": ["width", "height"], "Aspect ratio": ["width", "height"], "Resolution": ["width", "height"]});
  return <>{kieModel?<KieForm {...kie} visible={visible} page={params.mode} modelId={kieModel.id} onModel={setKie} prompt={params.prompt} local={{options:localOptions,onPick:id=>{setKie(null);onModel(id);}}}/>:null}
  <ModelDefaultsScope model={modelId} scope="video" bindings={savedBindings} draftKey="qwen-video-draft" restoreKey={restoreRequest?.key} restoreModel={restoreRequest?.job.request.model_id}><main className="video-page video-studio" hidden={!visible||!!kieModel}>
    <div className="vs-grid">
    <div className="vs-controls">
      <div className="vs-scroll">
      {incompatibleInput?<div className="message warning video-capability-warning" role="status"><span>FastH3 V2 supports text to video only. MiniMax H3 supports first and last frame images.<small className="missing-models"><a href="https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2#scope" target="_blank" rel="noreferrer">Model capabilities</a></small></span>{imageModel?<button className="button secondary" disabled={locked} onClick={()=>onModel(imageModel.id)}>Use {imageModel.title}</button>:null}</div>:models&&!ready?<div className="message warning"><span>{!sizeOk?`Use a size that fits ${chosen?.title||'this model'}: multiples of ${sizeRule.step}, up to ${sizeRule.maxPixels.toLocaleString('en-US')} pixels.`:'Connect a RunPod video endpoint in Settings.'}<small className="missing-models">{needed.map(id=>models.models.find(m=>m.id===id)).filter(m=>m&&!m.installed).map(m=>m!.title).join(' · ')}</small></span><button className="text-button" onClick={openSettings}>Settings</button></div>:null}
      <section className="panel vs-panel">
        {params.mode==='image'&&onImageUse?<ImageUse value="frame" disabled={locked} onChange={onImageUse}/>:null}
        {params.mode==='image'?<div className="vs-frames"><div className="section-heading"><h2>Input images</h2>{first&&last?<button className="text-button" disabled={locked} onClick={()=>{setFirst(last);setLast(first);}}>Swap</button>:null}{first||last?<button className="text-button" disabled={locked} onClick={()=>{setFirst(null);setLast(null);}}>Clear images</button>:null}</div><div className="video-frame-grid">{slot('First frame',first,'first')}{slot('Last frame (optional)',last,'last')}</div><small className="video-input-hint">Size follows the first image. A last frame with a different aspect ratio is cropped to fit.</small></div>:null}
        <div className="prompt-row"><label className="prompt-label" htmlFor="video-prompt">Prompt<span className="mode-label">{params.mode==='image'?'Image to video':'Text to video'}</span></label><PromptHistory scope="video" disabled={locked} onLoad={text=>{change('prompt',text);promptInput.current?.focus();}} onRun={text=>{change('prompt',text);generate(text);}}/></div>
        <PromptInput ref={promptInput} id="video-prompt" className="prompt-input" dir="auto" disabled={locked} value={params.prompt} placeholder="Describe the scene, what moves, the camera and any sounds…" onValueChange={text=>change('prompt',text)} mentions={frameMentions} onKeyDown={e=>{if((e.ctrlKey||e.metaKey)&&e.key==='Enter'){e.preventDefault();generate();}}}/>
        <div className="vs-fields"><div className="field vs-wide"><label htmlFor="video-model">Model</label><select id="video-model" disabled={locked} value={modelId} onChange={e=>e.target.value.startsWith('kie:')?setKie(e.target.value):onModel(e.target.value)}>{localOptions}<KieOptions models={kieModels} page={params.mode}/></select></div><AudioGuide api={api} value={params.audio_guide??null} disabled={locked} onChange={id=>change('audio_guide',id)} follow={params.audio_length!==false} onFollow={follow=>change('audio_length',follow)} onSeconds={setAudioSeconds}/><DurationField id="video-duration" frames={params.frames} range={frameRange} defaultFrames={snapFrames(initial.frames,frameRange)} disabled={locked||followsAudio} onChange={frames=>change('frames',frames)}/></div>
        <VideoSizePresets defaultSize={fitSize(initial.width,initial.height,sizeRule)} id="video" width={params.width} height={params.height} rule={sizeRule} disabled={locked} onChange={size=>setParams(p=>({...p,...size}))}/>
        {!busy&&!models?.remote?<VramFitHint resident={models?.resident} models={models?.models||[]} selected={chosen} gpu={gpu} onUse={onModel}/>:null}
      </section>
      <details className="disclosure vs-loras" open={params.loras.length?true:undefined}><summary>LoRAs<span className="summary-hint">{params.loras.length?`${params.loras.length} saved`:'Optional'}</span></summary><div className="details-body"><LoraStack value={params.loras} onChange={next=>change('loras',next)} loras={videoLoras} family={chosen?.family||''} prompt={params.prompt} onPrompt={next=>change('prompt',next)} onBrowse={()=>{window.location.hash='#civitai';}} disabled={locked}/></div></details>
      <VideoModelSettings model={chosen} profile={sampling} steps={steps} frames={params.frames} width={params.width} height={params.height} lastFrame={lastFrame}/><details className="disclosure video-advanced"><summary>Advanced settings<small className="summary-hint">{steps} steps · {params.randomize_seed?'Random seed':`Seed ${params.seed}`} · {usesOwnAudio?'Your audio':`Audio ${params.audio?'on':'off'}`}</small></summary><fieldset className="details-body video-settings" disabled={locked}><div className="field"><SettingLabel htmlFor="video-seed" label="Seed" value={'Random'} onReset={()=>setParams(p=>({...p,seed:0,randomize_seed:true}))}>Seed</SettingLabel><input id="video-seed" type="number" min="0" max="2147483647" value={params.seed} disabled={params.randomize_seed} onChange={e=>change('seed',Number(e.target.value))}/></div><div className="setting-toggle"><label className="checkbox-label align-field"><input type="checkbox" checked={params.randomize_seed} onChange={e=>change('randomize_seed',e.target.checked)}/>Random seed</label><ResetButton label="Random seed" onReset={()=>change('randomize_seed',true)}/></div><div className="setting-toggle"><label className="checkbox-label align-field"><input type="checkbox" checked={params.audio||usesOwnAudio} disabled={usesOwnAudio} onChange={e=>change('audio',e.target.checked)}/>Generate audio</label><ResetButton label="Generate audio" value="On" disabled={usesOwnAudio} onReset={()=>change("audio",true)}/></div><div className="field"><SettingLabel htmlFor="video-quality" label="Generation mode" onReset={()=>setParams(p=>({...p,quality:'standard',steps:null}))}>Generation mode</SettingLabel><select id="video-quality" value={fast?'fast':ltx?'ltx':params.quality} disabled={fast||ltx||!!chosen?.generation_defaults?.embedded_turbo||locked} onChange={e=>setParams(p=>({...p,quality:e.target.value,steps:null}))}>{ltx?<option value="ltx">LTX 2.5 distilled · {lastFrame?'8 steps':'8 + 3 refinement steps'}</option>:fast?<option value="fast">FastH3 · 8 steps</option>:<><option value="standard">{chosen?.generation_defaults?.embedded_turbo?'Turbo included in model':`Standard · ${createSampling(chosen,'standard').steps} steps`}</option><option value="turbo">Turbo · {createSampling(chosen,'turbo').steps} steps</option>{extraModes(chosen).map(([key,profile])=><option key={key} value={key}>{modeLabel(key,profile)}</option>)}</>}</select></div><div className="field video-output-field"><SettingLabel htmlFor="video-folder" label="Output folder" onReset={()=>api('/api/config').then(cfg=>change('output_dir',cfg.video_output_dir)).catch(e=>setError(e.message))}>Output folder</SettingLabel><input id="video-folder" value={params.output_dir} onChange={e=>change('output_dir',e.target.value)}/></div>
      <div className="field"><SettingLabel htmlFor="video-width" label="Width" onReset={()=>change('width',fitSize(initial.width,initial.height,sizeRule).width)}>Width (px)</SettingLabel><input id="video-width" type="number" min="256" max={sizeRule.maxSide} step={sizeRule.step} value={params.width} onChange={e=>change('width',Number(e.target.value))}/></div><div className="field"><SettingLabel htmlFor="video-height" label="Height" onReset={()=>change('height',fitSize(initial.width,initial.height,sizeRule).height)}>Height (px)</SettingLabel><input id="video-height" type="number" min="256" max={sizeRule.maxSide} step={sizeRule.step} value={params.height} onChange={e=>change('height',Number(e.target.value))}/></div><small className={`span-2 ${sizeOk?'':'video-size-error'}`}>Dimensions use multiples of {sizeRule.step}, up to {sizeRule.maxSide} px per side and {sizeRule.maxPixels.toLocaleString('en-US')} pixels.{ltx&&!lastFrame?' LTX 2.5 generates at half size, then doubles it.':''}</small>
      {!fast&&!ltx?<><div className="field"><SettingLabel htmlFor="video-steps" label="Steps" value={defaultSteps} onReset={()=>change('steps',null)}>Steps</SettingLabel><input id="video-steps" type="number" min="1" max="60" value={params.steps??defaultSteps} onChange={e=>change('steps',e.target.value===''?null:Number(e.target.value))}/></div></>:null}
      </fieldset></details>
      {job?.rewritten_prompt?<details className="disclosure"><summary>Rewritten prompt</summary><p className="details-body rewritten-text">{job.rewritten_prompt}</p></details>:null}
      <details className="history disclosure"><summary>Recent videos<span className="summary-hint">{history.length}</span><button className="text-button folder-button" onClick={e=>{e.preventDefault();api('/api/open-output?kind=video',{method:'POST'}).catch(e=>setError(e.message));}}>Open folder</button></summary><div className="details-body"><div className="history-grid">{history.map(item=><button key={item.id} className={`history-item ${result?.id===item.id?'selected':''}`} onClick={()=>{setResult(item);if(!busy)setJob(item);}}><img src={item.poster_url} alt="" loading="lazy"/><span>{item.request.prompt}</span></button>)}</div>{!history.length?<p>No videos yet.</p>:null}{result?<button className="text-button reuse-settings" disabled={locked} onClick={()=>restore(result)}>Reuse settings</button>:null}</div></details>
      </div>
      <div className="vs-action">
        {error?<div className="message error" role="alert"><span>{error}</span><button className="icon-button" onClick={()=>setError('')} aria-label="Dismiss error"><span className="vs-glyph" aria-hidden="true">×</span></button></div>:null}{notice?<div className="notice" role="status">{notice}</div>:null}{job?.status==='cancelled'?<div className="notice">Video generation cancelled.</div>:null}
        <div className="vs-action-row"><span className="vs-summary">{summary}<small>{models?.remote?'RunPod GPU':'Local GPU'} · Ctrl + Enter</small></span>{busy?<button className="text-button" onClick={()=>pollId&&api(`/api/jobs/${pollId}/cancel`,{method:'POST'}).catch(e=>setError(e.message))} title={job?.status==='queued'?'This job has not started. Remove it from the queue.':'Stop the video that is generating now.'}>{job?.status==='queued'?'Remove from queue':'Stop this job'}</button>:null}<button className="button primary vs-submit" disabled={locked||!ready} onClick={()=>generate()}>{submitting?<span className="train-spinner" aria-hidden="true"/>:null} {submitting?'Adding...':queueActive?'Add to queue':'Generate video'}</button></div>
      </div>
    </div>
    <section className="panel result-panel vs-result"><VideoOutput job={job} result={result} busy={busy} clock={clock} models={models} onSendVideo={onSendVideo} upscale={false}/></section>
    </div>
    <dialog ref={previewDialog} className="lightbox" onCancel={()=>setPreview(null)} onClick={e=>{if(e.target===previewDialog.current)setPreview(null);}}><button className="dialog-close icon-button" aria-label="Close preview" onClick={()=>setPreview(null)}><span className="vs-glyph" aria-hidden="true">×</span></button>{preview?<img className="lightbox-image" src={preview.url} alt={preview.name}/>:null}</dialog>
  </main></ModelDefaultsScope></>;
}
