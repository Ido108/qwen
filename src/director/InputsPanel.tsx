import {useEffect,useRef,useState} from 'react';
import {AudioGuide} from '../AudioGuide';
import {VideoImageLibrary,type VideoLibraryData} from '../VideoImageLibrary';
import {inputImage} from '../Gallery';
import type {Api,ModelState} from '../ModelSettings';
import {videoModelsFor,modelLabel,createModes,newMark} from '../videoModels';
import {modeLabel} from '../VideoModelSettings';
import type {AudioInput,DirectorSettings,ExactWords,FormatChoice,Options,ReferenceInput} from './directorTypes';
import {LlmPicker} from '../llm/LlmPicker';
import {saveSelection,type LlmSelection} from '../llm/authService';

/** The form of a project: what Ido gives (design 3.3, 15.2). */
export type Draft={title:string;brief:string;audio:AudioInput|null;exact_words:ExactWords;references:ReferenceInput[];format:FormatChoice;options:Partial<Options>};
/** The models the chosen technique needs that are not chosen yet (none is chosen by default). */
export function missingModels(options:Partial<Options>):string[]{
  const need:[keyof Options,string][]=options.technique==='keyframe'?[['image_model','the image model'],['t2v_model','the video model']]:
    [['ref_model','the video model with characters'],['t2v_model','the video model without characters']];
  return need.filter(([key])=>!options[key]).map(([,label])=>label);
}
export const EMPTY_DRAFT:Draft={title:'',brief:'',audio:null,exact_words:{kind:'none',value:''},references:[],format:'auto',options:{}};

const KINDS:[FormatChoice,string][]=[['auto','Automatic'],['music_clip','Music clip'],['podcast_interview','Podcast or interview'],['dialogue_scene','Dialogue scene'],['cartoon_scene','Cartoon scene'],['story_ad','Story or ad']];
const SIZES:[number,number][]=[[1344,768],[768,1344],[1024,576],[576,1024],[768,768],[768,448],[448,768]];

export function InputsPanel({api,library,models,form,onChange,readOnly,created,settings,onSettings,keyFocus,onConnect}:{
  api:Api;library:VideoLibraryData;models:ModelState|null;form:Draft;onChange:(patch:Partial<Draft>)=>void;readOnly:boolean;
  /** The audio and the pictures are fixed once the project exists. */
  created:boolean;settings:DirectorSettings|null;onSettings:(body:{elevenlabs_key?:string;elevenlabs_source?:'own'|'moise'})=>Promise<void>;
  keyFocus:number;onConnect:()=>void;
}){
  const [uploading,setUploading]=useState(false),[error,setError]=useState(''),[key,setKey]=useState(''),[more,setMore]=useState(false);
  const keyField=useRef<HTMLInputElement>(null);
  const [selection,setSelection]=useState<LlmSelection|null>(null);
  function chooseModel(next:LlmSelection){setSelection(next);saveSelection(api,next).catch(e=>setError((e as Error).message));}
  const options=form.options;
  const option=<K extends keyof Options>(name:K,value:Options[K])=>onChange({options:{...options,[name]:value}});
  const stopAfter=options.stop_after??'never';
  const keyframe=options.technique==='keyframe';
  const refModels=videoModelsFor(models?.models,'references').filter(m=>m.family==='minimax-h3-ref2va');
  const videoModels=videoModelsFor(models?.models,'create').filter(m=>!keyframe||createModes(m).includes('image'));
  const imageModels=(models?.models||[]).filter(m=>m.kind==='image');
  // The generation modes belong to the model that renders the characters.
  const modeModel=keyframe?videoModels.find(m=>m.id===options.t2v_model):refModels.find(m=>m.id===options.ref_model);
  const modeProfiles=modeModel?.generation_defaults?.profiles||{};
  const modelSelect=(name:'ref_model'|'t2v_model'|'image_model',label:string,list:{id:string;title:string;added_on?:string}[])=>
    <label className="dr-field"><span>{label}</span><select value={options[name]??''} disabled={readOnly}
      onChange={e=>onChange({options:{...options,[name]:e.target.value||null,...(name!=='image_model'?{quality:null}:{})}})}>
      <option value="">Choose a model</option>
      {options[name]&&!list.some(m=>m.id===options[name])?<option value={options[name]!}>{options[name]}</option>:null}
      {list.map(m=><option key={m.id} value={m.id}>{modelLabel(m.title)}{newMark(m)}</option>)}</select></label>;
  useEffect(()=>{if(!keyFocus)return;setMore(true);requestAnimationFrame(()=>keyField.current?.focus());},[keyFocus]);
  const lockedInputs=readOnly||created;
  function addReference(image:{id:string;subjectLabel?:string;personId?:string;name?:string}){
    if(form.references.some(r=>r.image_id===image.id))return;
    onChange({references:[...form.references,{image_id:image.id,name:'',label:image.subjectLabel||'person',person_id:image.personId??null,role_hint:''}]});
  }
  async function upload(files:File[]){
    setUploading(true);setError('');
    try{for(const file of files){const body=new FormData();body.append('files',file);const items=await api('/api/uploads',{method:'POST',body});addReference(items[0]);}}
    catch(e){setError((e as Error).message);}finally{setUploading(false);}
  }
  const setReference=(index:number,patch:Partial<ReferenceInput>)=>onChange({references:form.references.map((r,i)=>i===index?{...r,...patch}:r)});
  return <section className="panel vs-panel dr-inputs">
    <div className="section-heading"><h2>Director</h2></div>
    <div className="dr-field"><AudioGuide api={api} value={form.audio?.upload_id??null} disabled={lockedInputs}
      onChange={id=>onChange({audio:id?{upload_id:id,name:'',start:0,end:null}:null})}/></div>
    <label className="dr-field"><span>What you want</span><textarea dir="auto" value={form.brief} disabled={readOnly} placeholder="Who is in it, where it happens, the feeling"
      onChange={e=>onChange({brief:e.target.value})}/></label>
    <label className="dr-field"><span>Title</span><input value={form.title} disabled={readOnly} onChange={e=>onChange({title:e.target.value})}/></label>
    <div className="dr-field"><span>People and pictures</span>
      <div className="dr-refs">{form.references.map((ref,index)=><div className="dr-ref" key={ref.image_id}>
        <img src={inputImage(ref.image_id).url} alt={`Picture ${index+1}`}/>
        <input className="dr-input" aria-label={`Name of picture ${index+1}`} placeholder="Name" value={ref.name} disabled={lockedInputs} onChange={e=>setReference(index,{name:e.target.value})}/>
        <input className="dr-input dr-ref-label" aria-label={`Who is in picture ${index+1}`} placeholder="Who or what" value={ref.label} disabled={lockedInputs} onChange={e=>setReference(index,{label:e.target.value})}/>
        <button type="button" className="icon-button" aria-label={`Remove picture ${index+1}`} disabled={lockedInputs} onClick={()=>onChange({references:form.references.filter((_,i)=>i!==index)})}><span aria-hidden="true">×</span></button>
      </div>)}</div>
      {!lockedInputs?<VideoImageLibrary api={api} library={library} value={null} label="Add a picture from Library or People" disabled={uploading} cycle={false}
        onChoose={image=>addReference(image)} onUpload={files=>upload(files)}>Add a picture</VideoImageLibrary>:null}
      {error?<p role="alert" className="message error">{error}</p>:null}
    </div>
    <label className="checkbox-label"><input type="checkbox" checked={!!options.create_characters} disabled={lockedInputs}
      onChange={e=>option('create_characters',e.target.checked)}/>Create characters</label>
    {options.create_characters?<label className="dr-field"><span>Style</span><input value={options.character_style??''} maxLength={400} disabled={lockedInputs}
      placeholder="anime, 3D cartoon, claymation" onChange={e=>option('character_style',e.target.value)}/></label>:null}
    <label className="dr-field"><span>Kind</span><select value={form.format} disabled={readOnly||created} onChange={e=>onChange({format:e.target.value as FormatChoice})}>
      {KINDS.map(([value,label])=><option key={value} value={value}>{label}</option>)}</select></label>
    <div className="dr-grid2">
      <label className="dr-field"><span>Technique</span><select value={options.technique??'reference'} disabled={readOnly}
        onChange={e=>onChange({options:{...options,technique:e.target.value as Options['technique'],quality:null}})}>
        <option value="reference">Pictures to the video model</option><option value="keyframe">First frame for each part</option></select></label>
      {keyframe?modelSelect('image_model','Image model',imageModels):modelSelect('ref_model','Video model with characters',refModels)}
      {modelSelect('t2v_model',keyframe?'Video model':'Video model without characters',videoModels)}
      {Object.keys(modeProfiles).length>1?<label className="dr-field"><span>Generation mode</span><select value={options.quality&&modeProfiles[options.quality]?options.quality:modeModel?.generation_defaults?.quality||'standard'} disabled={readOnly} onChange={e=>onChange({options:{...options,quality:e.target.value}})}>
        {Object.entries(modeProfiles).map(([key,profile])=><option key={key} value={key}>{modeLabel(key,profile)}</option>)}</select></label>:null}
    </div>
    <label className="checkbox-label"><input type="checkbox" checked={stopAfter!=='never'} disabled={readOnly}
      onChange={e=>option('stop_after',e.target.checked?'plan':'never')}/>Show me the plan before rendering</label>
    <details className="disclosure" open={more} onToggle={e=>setMore((e.target as HTMLDetailsElement).open)}><summary>More</summary><div className="details-body dr-refs">
      <div className="dr-grid2">
        <label className="dr-field"><span>Exact words (optional)</span><select value={form.exact_words.kind} disabled={readOnly}
          onChange={e=>onChange({exact_words:{...form.exact_words,kind:e.target.value as ExactWords['kind']}})}><option value="none">None</option><option value="lyrics">Lyrics</option><option value="script">Script</option></select></label>
        <label className="dr-field"><span>Content</span><select value={options.content_level??'implied'} disabled={readOnly} onChange={e=>option('content_level',e.target.value as Options['content_level'])}>
          <option value="clean">Clean</option><option value="implied">Implied</option><option value="bold">Bold</option></select></label>
      </div>
      {form.exact_words.kind!=='none'?<label className="dr-field"><span>The words</span><textarea dir="auto" value={form.exact_words.value} disabled={readOnly}
        onChange={e=>onChange({exact_words:{...form.exact_words,value:e.target.value}})}/></label>:null}
      <div className="dr-grid2">
        <label className="dr-field"><span>Lip sync</span><select value={options.lipsync??'auto'} disabled={readOnly} onChange={e=>option('lipsync',e.target.value as Options['lipsync'])}>
          <option value="auto">Automatic</option><option value="none">None</option><option value="speakers">Where people speak</option></select></label>
        <label className="dr-field"><span>Lip sync amount</span><select value={options.lipsync_amount??'full'} disabled={readOnly} onChange={e=>option('lipsync_amount',e.target.value as Options['lipsync_amount'])}>
          <option value="full">Every sung line</option><option value="some">Some lines</option></select></label>
        <label className="dr-field"><span>Pictures</span><select value={options.reference_mode??'auto'} disabled={readOnly} onChange={e=>option('reference_mode',e.target.value as Options['reference_mode'])}>
          <option value="auto">Automatic</option><option value="leads_lineup">One picture of the leads</option><option value="part_cast_lineup">One picture per part</option><option value="separate">Separate faces</option></select></label>
        <label className="dr-field"><span>Voices when there is no audio</span><select value={options.voice_mode??'tts'} disabled={readOnly} onChange={e=>option('voice_mode',e.target.value as Options['voice_mode'])}>
          <option value="tts">Text to speech</option><option value="model">The video model's sound</option></select></label>
        <label className="dr-field"><span>Size</span><select value={`${options.width??1344}x${options.height??768}`} disabled={readOnly}
          onChange={e=>{const [width,height]=e.target.value.split('x').map(Number);onChange({options:{...options,width,height}});}}>
          {SIZES.map(([w,h])=><option key={`${w}x${h}`} value={`${w}x${h}`}>{w} × {h}</option>)}</select></label>
        <label className="dr-field"><span>Stop for my review</span><select value={stopAfter} disabled={readOnly} onChange={e=>option('stop_after',e.target.value as Options['stop_after'])}>
          <option value="analysis">After the analysis</option><option value="plan">After the plan</option><option value="never">Never</option></select></label>
      </div>
      <div className="dr-row"><span className="dr-grow dr-muted">Language model</span><button type="button" className="text-button" onClick={onConnect}>Manage connections</button></div>
      <LlmPicker api={api} value={selection} onChange={chooseModel}/>
      <div className="dr-field"><span>ElevenLabs key</span>
        <div className="dr-row"><input ref={keyField} className="dr-input dr-grow" type="password" autoComplete="off" value={key} placeholder={settings?.elevenlabs_saved?'Saved':'Paste your key'}
          onChange={e=>setKey(e.target.value)}/><button type="button" className="button secondary" disabled={!key.trim()} onClick={()=>onSettings({elevenlabs_key:key.trim()}).then(()=>setKey(''))}>Save key</button></div>
        {settings?.moise_available?<label className="checkbox-label"><input type="checkbox" checked={settings.elevenlabs_source==='moise'}
          onChange={e=>void onSettings({elevenlabs_source:e.target.checked?'moise':'own'})}/>Use the Moise key</label>:null}
      </div>
    </div></details>
  </section>;
}
