import {useEffect,useRef,useState} from 'react';
import {inputImage} from '../Gallery';
import type {Api} from '../ModelSettings';
import type {InputImage} from '../InputLibrary';
import {VideoImageLibrary,type VideoLibraryData} from '../VideoImageLibrary';
import type {Character,CharacterPatch,ProjectView} from './directorTypes';

type Swap={job:string;head:string;state:'working'|'ready'|'failed';message?:string};

/** A new picture for the character: another picture as it is, or a new person put into the character's own picture
 * (head swap), which keeps its pose, outfit, framing and background. */
function PictureChoice({api,url,library,character,onPicked}:{api:Api;url:string;library:VideoLibraryData;character:Character;onPicked:()=>void}){
  const [swap,setSwap]=useState<Swap|null>(null),[error,setError]=useState(''),[busy,setBusy]=useState(false);
  const alive=useRef(true);useEffect(()=>()=>{alive.current=false;},[]);
  const base=`${url}/cast/${character.id}`;
  const post=(path:string,body:unknown)=>api(base+path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  async function upload(files:File[]):Promise<InputImage|null>{
    const body=new FormData();body.append('files',files[0]);const items=await api('/api/uploads',{method:'POST',body});return items[0]||null;}
  async function watch(job:string,head:string){
    for(;;){
      await new Promise(r=>setTimeout(r,2000));
      if(!alive.current)return;
      const status=await api(`/api/jobs/${job}`).catch(()=>null);
      if(!status)continue;
      if(status.status==='succeeded'){setSwap({job,head,state:'ready'});return;}
      if(status.status==='failed'||status.status==='cancelled'){setSwap({job,head,state:'failed',message:status.message||'The picture was not made.'});return;}
    }
  }
  async function startSwap(head:string){
    setError('');
    try{const answer=await post('/swap',{image_id:head});setSwap({job:answer.job_id,head,state:'working'});
      // the user waits for this picture: it goes before the waiting renders (it is already running when the queue is empty)
      void api(`/api/jobs/${answer.job_id}/move`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({position:1})}).catch(()=>{});
      void watch(answer.job_id,head);}
    catch(e){setError((e as Error).message);}
  }
  async function pick(body:{job_id?:string;image_id?:string}){
    setBusy(true);setError('');
    try{await post('/pick',body);setSwap(null);onPicked();}catch(e){setError((e as Error).message);}finally{setBusy(false);}
  }
  const choosing=busy||swap?.state==='working';
  return <div className="dr-picture-choice">
    <div className="dr-row">
      <VideoImageLibrary api={api} library={library} value={null} cycle={false} disabled={choosing} label="Put a new person into this picture"
        onChoose={image=>void startSwap(image.id)} onUpload={async files=>{const image=await upload(files).catch(e=>{setError((e as Error).message);return null;});if(image)void startSwap(image.id);}}>Swap person</VideoImageLibrary>
      <VideoImageLibrary api={api} library={library} value={null} cycle={false} disabled={choosing} label="Use another picture for this character"
        onChoose={image=>void pick({image_id:image.id})} onUpload={async files=>{const image=await upload(files).catch(e=>{setError((e as Error).message);return null;});if(image)void pick({image_id:image.id});}}>Use another picture</VideoImageLibrary>
    </div>
    {swap?.state==='working'?<p className="dr-muted" role="status"><span className="dr-spinner" aria-hidden="true"/> Making the picture</p>:null}
    {swap?.state==='ready'?<div className="dr-row">
      <img className="dr-cast-picture dr-cast-picture-new" src={`/api/jobs/${swap.job}/image`} alt={`${character.name}, new picture`}/>
      <button type="button" className="button secondary" disabled={busy} onClick={()=>void pick({job_id:swap.job})}>Use this picture</button>
      <button type="button" className="text-button" disabled={busy} onClick={()=>void startSwap(swap.head)}>Try again</button>
      <button type="button" className="text-button" disabled={busy} onClick={()=>setSwap(null)}>Discard</button>
    </div>:null}
    {swap?.state==='failed'?<p role="alert" className="message error">{swap.message}</p>:null}
    {error?<p role="alert" className="message error">{error}</p>:null}
  </div>;
}

type Edit=Omit<CharacterPatch,'id'>;

function CharacterRow({character,editable,onSave,picture}:{character:Character;editable:boolean;onSave:(patch:CharacterPatch)=>Promise<void>;picture:{api:Api;url:string;library:VideoLibraryData;onPicked:()=>void}|null}){
  const [edit,setEdit]=useState<Edit>({}),[saving,setSaving]=useState(false);
  useEffect(()=>{setEdit({});},[character]);
  const value=<K extends keyof Edit>(key:K,fallback:Edit[K])=>(edit[key]??fallback);
  const set=(patch:Edit)=>setEdit(e=>({...e,...patch}));
  const marks=value('identity_marks',character.identity_marks)||[];
  const changed=Object.keys(edit).length>0;
  const tts=character.voice.tts;
  async function save(){setSaving(true);try{await onSave({id:character.id,...edit});setEdit({});}finally{setSaving(false);}}
  return <div className="dr-part">
    <div className="dr-part-body">
      <div className="dr-row">
        {character.reference.image_ids.map((id,i)=><img key={id} className="dr-cast-picture" src={id.startsWith('design:')?`/api/jobs/${id.slice(7)}/image`:inputImage(id).url} alt={`${character.name} ${i+1}`}/>)}
        <div className="dr-grow dr-refs">
          <div className="dr-grid2">
            <label className="dr-field"><span>Name</span><input value={value('name',character.name)} disabled={!editable} onChange={e=>set({name:e.target.value})}/></label>
            <label className="dr-field"><span>Shown</span><select value={value('on_screen',character.on_screen)?'on':'voice'} disabled={!editable} onChange={e=>set({on_screen:e.target.value==='on'})}>
              <option value="on">On screen</option><option value="voice">Voice only</option></select></label>
          </div>
          {character.why?<p className="dr-muted">{character.why}{character.confidence<0.6?<span className="dr-check-this"> Check this</span>:null}</p>:null}
          {editable&&picture&&character.on_screen?<PictureChoice {...picture} character={character}/>:null}
        </div>
      </div>
      <label className="dr-field"><span>Look</span><textarea dir="auto" value={value('look',character.look)} disabled={!editable} onChange={e=>set({look:e.target.value})}/></label>
      <div className="dr-grid2">
        <label className="dr-field"><span>Identity marks</span><input dir="auto" value={marks.join(', ')} disabled={!editable} placeholder="Separate with commas"
          onChange={e=>set({identity_marks:e.target.value.split(',').map(s=>s.trimStart()).filter((s,i,a)=>s||i===a.length-1)})}/></label>
        <label className="dr-field"><span>Height in the picture (pixels)</span><input type="number" min="100" step="10" value={edit.height_px??''} placeholder="Automatic" disabled={!editable}
          onChange={e=>set({height_px:e.target.value?Number(e.target.value):undefined})}/></label>
        {tts?<label className="dr-field"><span>Voice</span><input value={value('voice',character.voice)?.tts?.voice_id||''} disabled={!editable}
          onChange={e=>set({voice:{...character.voice,tts:{...tts,voice_id:e.target.value}}})}/></label>:null}
      </div>
      {editable&&changed?<div className="dr-row"><button type="button" className="button secondary" disabled={saving} onClick={()=>void save()}>Save</button>
        <button type="button" className="text-button" onClick={()=>setEdit({})}>Undo</button></div>:null}
    </div>
  </div>;
}

export function CastTable({view,editable,onSave,picture=null}:{view:ProjectView;editable:boolean;onSave:(patch:CharacterPatch)=>Promise<void>;
  picture?:{api:Api;url:string;library:VideoLibraryData;onPicked:()=>void}|null}){
  const characters=view.cast?.characters||[];
  if(!characters.length)return <p className="dr-muted">{view.state==='running'?'Finding the characters.':'No characters yet.'}</p>;
  return <div className="dr-parts">{characters.map(c=><CharacterRow key={c.id} character={c} editable={editable} picture={picture}
    onSave={patch=>onSave({...patch,identity_marks:patch.identity_marks?.map(s=>s.trim()).filter(Boolean)})}/>)}</div>;
}
