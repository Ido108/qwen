import {useEffect,useState} from 'react';
import type {Character,PartBody,PartView,SpeakerView} from './directorTypes';
import {AUDIO_SOURCES,PART_STATE,canUseAnyway,clock,joinShots,namesToTokens,problemText,splitShots,tokensToNames} from './directorState';

export type PartActions={
  save:(index:number,body:PartBody)=>Promise<void>;note:(index:number,text:string)=>Promise<void>;rerender:(index:number)=>Promise<void>;
  choose:(index:number,take:number)=>Promise<void>;accept:(index:number,take:number)=>Promise<void>;
  upload:(file:File)=>Promise<string>;
};

export function stateText(part:PartView):string{
  if(part.state==='rendering'&&part.step&&part.total_steps)return `Rendering ${part.step}/${part.total_steps}`;
  if(part.state==='queued'&&part.queue_position)return `In the queue (${part.queue_position})`;
  return PART_STATE[part.state];
}

export function PartCard({part,characters,speakers,editable,busy,actions}:{
  part:PartView;characters:Character[];speakers:SpeakerView[];editable:boolean;busy:boolean;actions:PartActions;
}){
  const names=Object.fromEntries(characters.map(c=>[c.id,c.name]));
  const fromPart=()=>splitShots(tokensToNames(part.writer_prompt,names));
  const [shots,setShots]=useState<string[]>(fromPart),[note,setNote]=useState(''),[saving,setSaving]=useState(false),[error,setError]=useState('');
  useEffect(()=>{setShots(fromPart());},[part.writer_prompt,characters.length]);
  const can=editable&&!busy;
  const prompt=namesToTokens(joinShots(shots),names);
  const changed=joinShots(fromPart())!==joinShots(shots);
  async function run(task:()=>Promise<void>){setSaving(true);setError('');try{await task();}catch(e){setError((e as Error).message);}finally{setSaving(false);}}
  const save=(body:PartBody)=>run(()=>actions.save(part.index,body));
  const issues=part.validation&&!part.validation.ok?part.validation.issues:[];
  const sources:[string,string][]=[...AUDIO_SOURCES,...speakers.map(s=>[`speaker:${s.id}`,s.name] as [string,string])];
  return <div className="dr-part-body">
    {part.timing.length?<p className="dr-muted">{part.timing.map(t=>`Shot ${t.shot}: ${clock(t.from)} to ${clock(t.to)}`).join(' · ')}</p>:null}
    {shots.map((text,i)=><label className="dr-shot" key={i}><span>Shot {i+1}</span>
      <textarea dir="auto" value={text} disabled={!can} onChange={e=>setShots(list=>list.map((s,j)=>j===i?e.target.value:s))}/></label>)}
    {can?<div className="dr-row">
      <button type="button" className="text-button" onClick={()=>setShots(list=>[...list,''])}>Add a shot</button>
      {shots.length>1?<button type="button" className="text-button" onClick={()=>setShots(list=>list.slice(0,-1))}>Remove the last shot</button>:null}
      {changed?<><button type="button" className="button secondary" disabled={saving} onClick={()=>void save({writer_prompt:prompt})}>Save</button>
        <button type="button" className="text-button" onClick={()=>setShots(fromPart())}>Undo</button></>:null}
    </div>:null}
    {issues.length?<ul className="dr-issues">{issues.map((issue,i)=><li key={i}>{issue.detail}</li>)}</ul>:null}
    <div className="dr-grid2">
      <div className="dr-field"><span>Cast</span><div className="dr-row">{characters.map(c=><label className="checkbox-label" key={c.id}>
        <input type="checkbox" checked={part.cast.includes(c.id)} disabled={!can}
          onChange={e=>void save({cast:e.target.checked?[...part.cast,c.id]:part.cast.filter(id=>id!==c.id)})}/>{c.name}</label>)}</div></div>
      <label className="dr-field"><span>Lip sync</span><select value={part.lipsync||''} disabled={!can} onChange={e=>void save({lipsync:e.target.value||null})}>
        <option value="">Off</option>{characters.filter(c=>part.cast.includes(c.id)||c.id===part.lipsync).map(c=><option key={c.id} value={c.id}>{c.name}</option>)}</select></label>
      <label className="dr-field"><span>Audio for the video</span><select value={part.audio_source} disabled={!can} onChange={e=>void save({audio_source:e.target.value})}>
        {!sources.some(([v])=>v===part.audio_source)?<option value={part.audio_source}>{part.audio_source}</option>:null}
        {sources.map(([value,label])=><option key={value} value={value}>{label}</option>)}</select></label>
      <label className="dr-field"><span>Engine</span><select value={part.engine} disabled={!can} onChange={e=>void save({engine:e.target.value as PartBody['engine']})}>
        <option value="ref2va">Character reference</option><option value="t2v">Text to video</option></select></label>
    </div>
    <div className="dr-field"><span>Opening picture</span><div className="dr-row">
      {part.opening_picture?<img className="dr-opening" src={`/api/uploads/${part.opening_picture}`} alt={`Opening picture of part ${part.index+1}`}/>:null}
      <label className="button secondary">{part.opening_picture?'Change':'Choose'}
        <input type="file" accept="image/png,image/jpeg,image/webp" hidden disabled={!can||saving}
          onChange={e=>{const file=e.target.files?.[0];e.target.value='';if(file)void run(()=>actions.upload(file).then(id=>actions.save(part.index,{opening_picture:id})));}}/></label>
      {part.opening_picture?<button type="button" className="text-button" disabled={!can||saving} onClick={()=>void save({opening_picture:null})}>Remove</button>:null}
    </div></div>
    <div className="dr-row">
      <label className="checkbox-label"><input type="checkbox" checked={part.locked} disabled={!can} onChange={e=>void save({locked:e.target.checked})}/>Lock</label>
      <span className="dr-grow"/>
      <button type="button" className="button secondary" disabled={!editable||saving} onClick={()=>void run(()=>actions.rerender(part.index))}>Render again</button>
    </div>
    <div className="dr-row">
      <input className="dr-input dr-grow" dir="auto" aria-label={`Note for part ${part.index+1}`} placeholder="What to change in this part" value={note} disabled={!can} onChange={e=>setNote(e.target.value)}/>
      <button type="button" className="button secondary" disabled={!can||!note.trim()||saving} onClick={()=>void run(()=>actions.note(part.index,note.trim()).then(()=>setNote('')))}>Rewrite with a note</button>
    </div>
    {part.takes.length?<div className="dr-takes">{part.takes.map(take=>{
      const problems=[...(take.qa?.problems||[]),...(take.qa?.second_check?.problems||[])];
      return <div key={take.take} className={`dr-take${take.chosen?' dr-chosen':''}`} title={`Seed ${take.seed}`}>
        {take.poster_url&&take.job_id?<a href={`/api/jobs/${take.job_id}/video`} target="_blank" rel="noreferrer"><img src={take.poster_url} alt={`Part ${part.index+1}, take ${take.take}`}/></a>:<div className="dr-poster"/>}
        <span>Take {take.take}{take.chosen?' · used':''}{take.status==='failed'?' · failed':take.status==='cancelled'?' · cancelled':''}{take.qa?.verdict==='ok'?' · ✓':''}</span>
        {problems.length?<ul className="dr-issues">{problems.map((p,i)=><li key={i}>{problemText(p)}</li>)}</ul>:null}
        {take.sheet_url?<a className="text-button" href={take.sheet_url} target="_blank" rel="noreferrer">Check sheet</a>:null}
        {take.status==='succeeded'&&!take.chosen&&take.qa?.severity!=='hard'&&editable?<button type="button" className="text-button" disabled={saving}
          onClick={()=>void run(()=>actions.choose(part.index,take.take))}>Use this take</button>:null}
        {canUseAnyway(part,take)&&editable?<button type="button" className="text-button" disabled={saving}
          onClick={()=>void run(()=>actions.accept(part.index,take.take))}>Use anyway</button>:null}
      </div>;})}</div>:null}
    {error?<p role="alert" className="message error">{error}</p>:null}
  </div>;
}
