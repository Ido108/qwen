import {useEffect,useState} from 'react';
import {inputImage} from '../Gallery';
import type {Character,CharacterPatch,ProjectView} from './directorTypes';

type Edit=Omit<CharacterPatch,'id'>;

function CharacterRow({character,editable,onSave}:{character:Character;editable:boolean;onSave:(patch:CharacterPatch)=>Promise<void>}){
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

export function CastTable({view,editable,onSave}:{view:ProjectView;editable:boolean;onSave:(patch:CharacterPatch)=>Promise<void>}){
  const characters=view.cast?.characters||[];
  if(!characters.length)return <p className="dr-muted">{view.state==='running'?'Finding the characters.':'No characters yet.'}</p>;
  return <div className="dr-parts">{characters.map(c=><CharacterRow key={c.id} character={c} editable={editable}
    onSave={patch=>onSave({...patch,identity_marks:patch.identity_marks?.map(s=>s.trim()).filter(Boolean)})}/>)}</div>;
}
