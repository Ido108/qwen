import {useEffect,useRef,useState,type ReactNode} from 'react';
import type {Api,ModelState} from './ModelSettings';
import type {SavedJob} from './JobQueue';
import type {SendVideo} from './SendVideoTo';
import type {UploadedVideo} from './mediaUpload';
import {VideoOutput} from './VideoOutput';
import {VideoImageLibrary,type VideoLibraryData} from './VideoImageLibrary';
import {FilePicker} from './FilePicker';
import {VideoPick,usePortraitJob} from './PortraitInputs';
import {AudioGuide} from './AudioGuide';
import {byTask,byVendor,estimate,formatCredits,formatEstimate,initialValues,missingField,optionLabel,shown,visibleValues,
  type KieField,type KieModel,type KiePage,type KieValue,type KieValues} from './kieTypes';
import './video-studio.css';
import './kie.css';

let catalogLoad:Promise<KieModel[]>|null=null;
let catalogNow:KieModel[]=[];
/** The Kie.ai models, loaded once for every page. */
export function useKieCatalog(api:Api){
  const [models,setModels]=useState<KieModel[]>(catalogNow);
  useEffect(()=>{let alive=true;
    catalogLoad=catalogLoad||api('/api/kie/catalog').then((r:{models:KieModel[]})=>{catalogNow=r.models;return r.models;}).catch((e:Error)=>{catalogLoad=null;throw e;});
    catalogLoad.then(list=>{if(alive)setModels(list);}).catch(()=>{});return()=>{alive=false;};},[api]);
  return models;
}
export const kieTitle=(id:string)=>catalogNow.find(m=>m.id===id)?.title||id;

export type KieStatus={ready:boolean;balance:number|null;error:string};
export const KIE_KEY_EVENT='qwen-kie-key';
export function useKieStatus(api:Api,active:boolean){
  const [status,setStatus]=useState<KieStatus|null>(null);
  useEffect(()=>{if(!active)return;let alive=true;const load=()=>api('/api/kie/status').then((s:KieStatus)=>{if(alive)setStatus(s);}).catch(()=>{});
    load();window.addEventListener(KIE_KEY_EVENT,load);return()=>{alive=false;window.removeEventListener(KIE_KEY_EVENT,load);};},[api,active]);
  return status;
}

/** The Kie.ai model a video page uses instead of its own models (null: the page's own model). */
export function useKieChoice(page:string):[string|null,(id:string|null)=>void]{
  const key='qwen-kie-model-'+page;
  const [choice,setChoice]=useState<string|null>(()=>{try{return localStorage.getItem(key);}catch{return null;}});
  useEffect(()=>{try{if(choice)localStorage.setItem(key,choice);else localStorage.removeItem(key);}catch{}},[key,choice]);
  return [choice,setChoice];
}

/** The paid models of a page, one group per vendor, for the page's own model select. */
export function KieOptions({models,page}:{models:KieModel[];page:KiePage}){
  return <>{byVendor(models,page).map(([vendor,items])=><optgroup key={vendor} label={`Kie.ai · ${vendor}`}>{items.map(m=><option key={m.id} value={m.id}>{m.title}</option>)}</optgroup>)}</>;
}

const VALUES_KEY='qwen-kie-values';
function savedValues():Record<string,KieValues>{try{return JSON.parse(localStorage.getItem(VALUES_KEY)||'{}');}catch{return {};}}
const imageThumb=(id:string)=>id.startsWith('example:')?`/examples/${id.slice(8)}`:`/api/uploads/${id}/thumb`;
const list=(value:KieValue)=>Array.isArray(value)?value as string[]:typeof value==='string'&&value?[value]:[];

type Context={api:Api;library:VideoLibraryData;token:string;disabled:boolean;videos:Record<string,UploadedVideo>;onVideo:(video:UploadedVideo)=>void;onAudioSeconds:(id:string,seconds:number|null)=>void};

function Images({field,ids,single,onChange,ctx}:{field:KieField;ids:string[];single:boolean;onChange:(ids:string[])=>void;ctx:Context}){
  const max=single?1:field.max_items??99;
  const [busy,setBusy]=useState(false),[error,setError]=useState('');
  async function upload(files:File[]){setBusy(true);setError('');try{const body=new FormData();files.slice(0,max-ids.length).forEach(file=>body.append('files',file));
    const images:{id:string}[]=await ctx.api('/api/uploads',{method:'POST',body});onChange([...ids,...images.map(i=>i.id)].slice(0,max));}catch(e){setError((e as Error).message);}finally{setBusy(false);}}
  return <div className="kie-images">
    {ids.length?<div className="kie-thumbs">{ids.map((id,i)=><div className="kie-thumb checker" key={id+i}><img src={imageThumb(id)} alt={`${field.label} ${i+1}`}/><button type="button" className="input-remove" disabled={ctx.disabled} aria-label={`Remove ${field.label.toLowerCase()}${single?'':' '+(i+1)}`} onClick={()=>onChange(ids.filter((_,j)=>j!==i))}><span aria-hidden="true">×</span></button></div>)}</div>:null}
    {ids.length<max?<div className="input-sources"><FilePicker className="button secondary" multiple={max>1} disabled={ctx.disabled||busy} onFiles={files=>void upload(files)}>{busy?'Uploading…':'Upload'}</FilePicker>
      <VideoImageLibrary api={ctx.api} library={ctx.library} value={null} cycle={false} className="button secondary" label={`Library or People for ${field.label.toLowerCase()}`} disabled={ctx.disabled} onChoose={image=>onChange([...ids,image.id].slice(0,max))} onUpload={files=>upload(files)}/></div>:null}
    {error?<small role="alert" className="kie-error">{error}</small>:null}
  </div>;
}

function Videos({field,ids,single,onChange,ctx}:{field:KieField;ids:string[];single:boolean;onChange:(ids:string[])=>void;ctx:Context}){
  const max=single?1:field.max_items??99;
  const title=(i:number)=>max>1?`${field.label} ${i+1}`:field.label;
  const hint=field.required?'Required':'Optional';
  const help=field.help?<small className="kie-help">{field.help}</small>:null;
  return <>{ids.map((id,i)=><VideoPick key={id+i} title={title(i)} hint={hint} video={ctx.videos[id]||null} token={ctx.token} disabled={ctx.disabled}
      onVideo={video=>{if(video){ctx.onVideo(video);onChange(ids.map((x,j)=>j===i?video.id:x));}else onChange(ids.filter((_,j)=>j!==i));}}>{help}</VideoPick>)}
    {ids.length<max?<VideoPick title={title(ids.length)} hint={hint} video={null} token={ctx.token} disabled={ctx.disabled} onVideo={video=>{if(video){ctx.onVideo(video);onChange([...ids,video.id]);}}}>{help}</VideoPick>:null}</>;
}

function Audios({field,ids,single,onChange,ctx}:{field:KieField;ids:string[];single:boolean;onChange:(ids:string[])=>void;ctx:Context}){
  const max=single?1:field.max_items??99;
  const label=(i:number)=><>{max>1?`${field.label} ${i+1}`:field.label}{field.required?null:<small>Optional</small>}</>;
  return <div className="kie-audios">{ids.map((id,i)=><AudioGuide key={id+i} api={ctx.api} label={label(i)} value={id} disabled={ctx.disabled} onSeconds={seconds=>ctx.onAudioSeconds(id,seconds)} onChange={next=>onChange(next?ids.map((x,j)=>j===i?next:x):ids.filter((_,j)=>j!==i))}/>)}
    {ids.length<max?<AudioGuide key={'new'+ids.length} api={ctx.api} label={label(ids.length)} value={null} disabled={ctx.disabled} onChange={next=>{if(next)onChange([...ids,next]);}}/>:null}
    {field.help?<small className="kie-help">{field.help}</small>:null}</div>;
}

function Rows({field,value,onChange,ctx,id}:{field:KieField;value:KieValue;onChange:(value:KieValue)=>void;ctx:Context;id:string}){
  const rows=Array.isArray(value)?value as Record<string,KieValue>[]:[],items=field.item_fields!;
  const blank=()=>Object.fromEntries(items.filter(f=>f.default!==undefined).map(f=>[f.key,f.default]));
  return <div className="kie-rows">
    {rows.map((row,i)=><fieldset className="kie-row" key={i} disabled={ctx.disabled}><legend>{field.label} {i+1}</legend>
      {items.filter(f=>shown(f,items,row)).map(sub=><Field key={sub.key} id={`${id}-${i}`} field={sub} value={row[sub.key]} ctx={ctx} onChange={next=>onChange(rows.map((r,j)=>j===i?{...r,[sub.key]:next}:r))}/>)}
      <button type="button" className="text-button" onClick={()=>onChange(rows.filter((_,j)=>j!==i))}>Remove</button></fieldset>)}
    {rows.length<(field.max_items??99)?<button type="button" className="button secondary" disabled={ctx.disabled} onClick={()=>onChange([...rows,blank()])}>Add {field.label.toLowerCase()}</button>:null}
  </div>;
}

/** One input of a Kie model, by its type in the catalog. */
function Field({field,value,onChange,ctx,id:prefix}:{field:KieField;value:KieValue;onChange:(value:KieValue)=>void;ctx:Context;id:string}){
  const id=`${prefix}-${field.key}`;
  const help=field.help&&!['video','videos','audio','audios'].includes(field.type)?<small className="kie-help">{field.help}</small>:null;
  const label=<label htmlFor={id}>{field.label}{field.required||field.type==='bool'?null:<small>Optional</small>}</label>;
  const media=['image','images','video','videos','audio','audios'].includes(field.type);
  if(media){
    const single=!field.type.endsWith('s'),ids=list(value),set=(next:string[])=>onChange(single?(next[0]??null):next);
    if(field.type.startsWith('video'))return <Videos field={field} ids={ids} single={single} onChange={set} ctx={ctx}/>;
    if(field.type.startsWith('audio'))return <div className="field kie-wide"><Audios field={field} ids={ids} single={single} onChange={set} ctx={ctx}/></div>;
    return <div className="field kie-wide"><span className="kie-label">{field.label}{field.required?null:<small>Optional</small>}{!single&&field.max_items?<small>up to {field.max_items}</small>:null}</span><Images field={field} ids={ids} single={single} onChange={set} ctx={ctx}/>{help}</div>;
  }
  if(field.type==='bool')return <div className="field kie-check"><label className="checkbox-label"><input id={id} type="checkbox" checked={value===true} disabled={ctx.disabled} onChange={e=>onChange(e.target.checked)}/>{field.label}</label>{help}</div>;
  if(field.type==='select'){const options=field.options||[];const current=value==null?'':String(value);
    return <div className="field">{label}<select id={id} value={current} disabled={ctx.disabled} onChange={e=>onChange(e.target.value===''?null:options.find(o=>String(o)===e.target.value)??null)}>
      {field.default===undefined?<option value="">{field.required?'Choose':'Not set'}</option>:null}{options.map(o=><option key={String(o)} value={String(o)}>{optionLabel(field,o)}</option>)}</select>{help}</div>;}
  if(field.type==='number'||field.type==='integer')return <div className="field">{label}<input id={id} type="number" min={field.min} max={field.max} step={field.step??(field.type==='integer'?1:'any')} value={value==null?'':String(value)} disabled={ctx.disabled}
    onChange={e=>onChange(e.target.value===''?null:Number(e.target.value))}/>{help}</div>;
  if(field.type==='prompt')return <div className="field kie-wide">{label}<textarea id={id} className="prompt-input" dir="auto" rows={4} maxLength={field.max_length} value={typeof value==='string'?value:''} disabled={ctx.disabled} onChange={e=>onChange(e.target.value)}/>{help}</div>;
  if(field.type==='json'){
    if(field.item_fields)return <div className="field kie-wide"><span className="kie-label">{field.label}{field.required?null:<small>Optional</small>}</span><Rows id={id} field={field} value={value} onChange={onChange} ctx={ctx}/>{help}</div>;
    return <div className="field kie-wide">{label}<textarea id={id} dir="ltr" rows={3} spellCheck={false} value={typeof value==='string'?value:value==null?'':JSON.stringify(value)} disabled={ctx.disabled} onChange={e=>onChange(e.target.value)}/>{help}</div>;
  }
  return <div className="field kie-wide">{label}<input id={id} dir="auto" maxLength={field.max_length} value={typeof value==='string'?value:''} disabled={ctx.disabled} onChange={e=>onChange(e.target.value)}/>{help}</div>;
}

/** Every media id in the values, with the type of its field (rows included). */
function mediaIds(fields:KieField[],values:KieValues,type:'video'|'audio'):string[]{
  return fields.filter(f=>shown(f,fields,values)).flatMap(f=>f.item_fields&&Array.isArray(values[f.key])?(values[f.key] as Record<string,KieValue>[]).flatMap(row=>mediaIds(f.item_fields!,row,type))
    :f.type.startsWith(type)?list(values[f.key]):[]);
}

/** What every page passes on to its Kie.ai form. */
export type KieShared={api:Api;token:string;library:VideoLibraryData;models:ModelState|null;onSendVideo:SendVideo;openSettings:()=>void;onQueued:()=>void};

/** The one form for any Kie.ai model. On a video page the page fixes the list (its own models first); on the Kie.ai page
 * every model is listed by task. */
export function KieForm({api,token,library,models,onSendVideo,visible,page,modelId,onModel,local,prompt='',openSettings,onQueued,restoreRequest}:{
  api:Api;token:string;library:VideoLibraryData;models:ModelState|null;onSendVideo:SendVideo;visible:boolean;page?:KiePage;modelId?:string|null;onModel?:(id:string)=>void;
  local?:{options:ReactNode;onPick:(id:string)=>void};prompt?:string;openSettings:()=>void;onQueued:()=>void;restoreRequest?:{job:SavedJob;key:number}|null;
}){
  const catalog=useKieCatalog(api);const status=useKieStatus(api,visible);
  const [ownModel,setOwnModel]=useState<string|null>(()=>{try{return localStorage.getItem('qwen-kie-model');}catch{return null;}});
  const choices=page?catalog.filter(m=>m.pages.includes(page)):catalog;
  const chosenId=page?modelId:ownModel;
  const model=choices.find(m=>m.id===chosenId)||(page?undefined:choices[0]);
  const [values,setValues]=useState<KieValues>({});const [loaded,setLoaded]=useState<string|null>(null);
  const [outputDir,setOutputDir]=useState(()=>{try{return localStorage.getItem('qwen-kie-output')||'';}catch{return '';}});
  const [videos,setVideos]=useState<Record<string,UploadedVideo>>({});const [audioSeconds,setAudioSeconds]=useState<Record<string,number>>({});
  const [submitting,setSubmitting]=useState(false);
  const run=usePortraitJob(api,'kie-video',onQueued);
  const restoredKey=useRef<number|null>(null);
  // The values of the chosen model: those used last with it, or its defaults; a restored job brings its own.
  useEffect(()=>{if(!model||loaded===model.id)return;const r=restoreRequest?.job.request;
    const fresh=!!restoreRequest&&restoredKey.current!==restoreRequest.key&&r?.model_id===model.id;if(fresh)restoredKey.current=restoreRequest!.key;
    setValues(initialValues(model,fresh?r!.values:savedValues()[model.id],prompt));setLoaded(model.id);},[model?.id,loaded]);
  useEffect(()=>{if(!model||loaded!==model.id)return;try{localStorage.setItem(VALUES_KEY,JSON.stringify({...savedValues(),[model.id]:values}));}catch{}},[values]);
  useEffect(()=>{try{if(!page&&model)localStorage.setItem('qwen-kie-model',model.id);localStorage.setItem('qwen-kie-output',outputDir);}catch{}},[model?.id,outputDir]);
  useEffect(()=>{if(!restoreRequest)return;const job=restoreRequest.job;if(!page)setOwnModel(job.request.model_id);setLoaded(null);
    if(job.request.output_dir)setOutputDir(job.request.output_dir);if(job.status==='succeeded')run.setResult(job);run.setNotice('Settings restored.');},[restoreRequest]);
  // The length of the chosen videos, for the price estimate.
  const videoIds=model?mediaIds(model.fields,values,'video'):[];
  useEffect(()=>{for(const id of videoIds)if(!videos[id])api(`/api/video-uploads/${id}/metadata`).then((v:UploadedVideo)=>setVideos(old=>({...old,[v.id]:v}))).catch(()=>{});},[videoIds.join(',')]);
  const media={video:videoIds.reduce((sum,id)=>sum+(videos[id]?.duration_seconds||0),0),audio:model?mediaIds(model.fields,values,'audio').reduce((sum,id)=>sum+(audioSeconds[id]||0),0):0};
  const cost=model?estimate(model,values,media):null;
  const missing=model?missingField(model,values):null;
  const ready=!!model&&!!status?.ready&&!missing&&!submitting;
  const ctx:Context={api,library,token,disabled:submitting,videos,onVideo:video=>setVideos(old=>({...old,[video.id]:video})),onAudioSeconds:(id,seconds)=>setAudioSeconds(old=>({...old,[id]:seconds||0}))};
  function pick(id:string){
    if(!id.startsWith('kie:')){local?.onPick(id);return;}
    if(page)onModel?.(id);else setOwnModel(id);run.setError('');
  }
  async function generate(){
    if(!model||!ready)return;setSubmitting(true);
    if(await run.submit('/api/kie/generate',{model_id:model.id,values:visibleValues(model,values),output_dir:outputDir}))run.setNotice('');
    setSubmitting(false);
  }
  const fields=model?model.fields.filter(f=>shown(f,model.fields,values)):[];
  const set=(key:string)=>(value:KieValue)=>setValues(v=>({...v,[key]:value}));
  const groups=page?byVendor(choices).map(([vendor,items])=>[`Kie.ai · ${vendor}`,items] as [string,KieModel[]]):byTask(catalog);
  return <main className="video-page video-studio kie-page" hidden={!visible}>
    <div className="vs-grid">
    <div className="vs-controls"><div className="vs-scroll">
      {status&&!status.ready?<div className="message warning kie-key-needed" role="status"><span>Add your Kie.ai API key in Settings.</span><button type="button" className="button secondary" onClick={openSettings}>Open Settings</button></div>:null}
      {status?.error?<div className="message warning kie-key-needed" role="status"><span>{status.error}</span><button type="button" className="button secondary" onClick={openSettings}>Open Settings</button></div>:null}
      <section className="panel vs-panel kie-panel">
        <div className="field kie-wide"><label htmlFor={`kie-model-${page||'all'}`}>Model</label><select id={`kie-model-${page||'all'}`} value={model?.id||''} disabled={submitting} onChange={e=>pick(e.target.value)}>
          {model?null:<option value="">Loading…</option>}{local?.options}{groups.map(([label,items])=><optgroup key={label} label={label}>{items.map(m=><option key={m.id} value={m.id}>{page?m.title:`${m.title} · ${m.vendor}`}</option>)}</optgroup>)}</select>
          {model?<small className="kie-help">{model.note}</small>:null}</div>
        {model&&loaded===model.id?<div className="vs-fields kie-fields">{fields.filter(f=>!f.advanced).map(f=><Field key={model.id+f.key} id={`kie-${page||'all'}`} field={f} value={values[f.key]} onChange={set(f.key)} ctx={ctx}/>)}</div>:null}
      </section>
      {model&&loaded===model.id?<details className="disclosure kie-advanced"><summary>Advanced settings</summary><div className="details-body vs-fields kie-fields">
        {fields.filter(f=>f.advanced).map(f=><Field key={model.id+f.key} id={`kie-${page||'all'}`} field={f} value={values[f.key]} onChange={set(f.key)} ctx={ctx}/>)}
        <div className="field kie-wide"><label htmlFor={`kie-folder-${page||'all'}`}>Output folder</label><input id={`kie-folder-${page||'all'}`} placeholder="Videos folder of the app" value={outputDir} onChange={e=>setOutputDir(e.target.value)}/></div>
      </div></details>:null}
    </div>
    <div className="vs-action">
      {run.error?<div className="message error" role="alert"><span>{run.error}</span><button className="icon-button" onClick={()=>run.setError('')} aria-label="Dismiss error">×</button></div>:null}
      {run.notice?<div className="notice" role="status">{run.notice}</div>:null}
      <div className="vs-action-row"><span className="vs-summary">{missing?`Add ${missing.label.toLowerCase()}`:cost?formatEstimate(cost):model?.title||'Kie.ai'}<small>Kie.ai{status?.balance!=null?` · ${formatCredits(status.balance)}`:''}</small></span>
        {run.busy?<button className="text-button" onClick={run.stop}>Stop this job</button>:null}
        <button className="button primary vs-submit" disabled={!ready} onClick={()=>void generate()}>{submitting?<span className="train-spinner" aria-hidden="true"/>:null}Generate</button></div>
      {model?.price.extra&&cost?<small className="kie-help kie-price-note">{model.price.extra}</small>:null}
    </div></div>
    <section className="panel vs-result"><VideoOutput job={run.job} result={run.result} busy={run.busy} clock={run.clock} models={models} onSendVideo={onSendVideo}/>
      {run.history.length?<details className="disclosure vs-history"><summary>Recent videos <span className="summary-hint">{run.history.length}</span></summary><div className="vs-history-grid">{run.history.slice(0,12).map(item=><button key={item.id} onClick={()=>run.setResult(item)}><img src={item.poster_url} alt=""/><span>{item.request.title}</span></button>)}</div></details>:null}
    </section></div>
  </main>;
}


/** Settings: the Kie.ai API key (saved in this computer's secure store) and the credits left. */
export function KieSettings({api}:{api:Api}){
  const status=useKieStatus(api,true);
  const [key,setKey]=useState(''),[saving,setSaving]=useState(false),[error,setError]=useState('');
  async function save(value:string){setSaving(true);setError('');try{await api('/api/kie/key',{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({key:value})});setKey('');window.dispatchEvent(new Event(KIE_KEY_EVENT));}catch(e){setError((e as Error).message);}finally{setSaving(false);}}
  return <section className="cloud-settings kie-settings"><div className="cloud-settings-heading"><div><h3>Kie.ai</h3><p>Paid video models. Get a key at <a href="https://kie.ai/api-key" target="_blank" rel="noreferrer">kie.ai/api-key</a>.</p></div>
      {status?<span className={status.ready&&!status.error?'cloud-connected':'cloud-unconnected'}>{status.ready?status.balance!=null?formatCredits(status.balance):'Key saved':'Key needed'}</span>:null}</div>
    <div className="cloud-field-grid"><label>Kie.ai API key<input type="password" value={key} onChange={e=>setKey(e.target.value)} placeholder={status?.ready?'Saved · leave blank to keep':'Kie.ai API key'} autoComplete="off"/></label></div>
    <div className="cloud-actions"><button className="button" disabled={saving||!key.trim()} onClick={()=>void save(key)}>{saving?'Saving…':'Save'}</button>{status?.ready?<button className="button secondary" disabled={saving} onClick={()=>void save('')}>Remove</button>:null}</div>
    {status?.error?<p className="cloud-error" role="alert">{status.error}</p>:null}{error?<p className="cloud-error" role="alert">{error}</p>:null}
  </section>;
}
