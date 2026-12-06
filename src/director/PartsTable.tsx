import {useRef,useState} from 'react';
import type {PartView,ProjectView} from './directorTypes';
import {clock,mediaKey,planOutOfDate,renderTime} from './directorState';
import {PartCard,stateText,type PartActions} from './PartCard';

function Timeline({parts,open,onOpen,editable,busy,onBorder}:{parts:PartView[];open:number|null;onOpen:(index:number)=>void;editable:boolean;busy:Set<number>;
  onBorder:(index:number,end:number)=>Promise<void>}){
  const bar=useRef<HTMLDivElement>(null);
  const [drag,setDrag]=useState<{index:number;t:number}|null>(null);
  const first=parts[0].start,last=parts[parts.length-1].end,total=Math.max(0.01,last-first);
  const timeAt=(clientX:number)=>{const box=bar.current!.getBoundingClientRect();return first+Math.max(0,Math.min(1,(clientX-box.left)/box.width))*total;};
  return <div className="dr-timeline" ref={bar} aria-label="Parts"
    onPointerMove={e=>{if(drag)setDrag({...drag,t:timeAt(e.clientX)});}}
    onPointerUp={()=>{if(!drag)return;const moved=drag;setDrag(null);if(Math.abs(moved.t-parts[moved.index].end)>0.04)void onBorder(moved.index,moved.t);}}
    onPointerCancel={()=>setDrag(null)}>
    {parts.map((part,i)=>{
      const end=drag?.index===i?drag.t:part.end,start=drag?.index===i-1?drag.t:part.start;
      return <button type="button" key={part.index} className={`dr-block dr-state-${part.state}`} aria-pressed={open===part.index}
        style={{flex:`0 0 ${Math.max(0,(end-start)/total*100)}%`}} title={`Part ${part.index+1}: ${clock(part.start)} to ${clock(part.end)}, ${stateText(part)}`}
        onClick={()=>onOpen(part.index)}>{part.index+1}</button>;})}
    {editable?parts.slice(0,-1).map((part,i)=>busy.has(part.index)||busy.has(part.index+1)||busy.has(-1)?null:
      <span key={part.index} role="separator" aria-label={`Border between parts ${part.index+1} and ${part.index+2}`}
        className={`dr-handle${drag?.index===i?' dr-dragging':''}`} style={{left:`${((drag?.index===i?drag.t:part.end)-first)/total*100}%`}}
        onPointerDown={e=>{e.preventDefault();(e.currentTarget.parentElement as HTMLElement).setPointerCapture(e.pointerId);setDrag({index:i,t:part.end});}}/>):null}
  </div>;
}

export function PartsTable({view,editable,busy,actions,onBorder,onRewrite,selected,onSelect}:{
  view:ProjectView;editable:boolean;busy:Set<number>;actions:PartActions;onBorder:(index:number,end:number)=>Promise<void>;
  onRewrite:(note:string,keepLocked:boolean)=>Promise<void>;selected:number[];onSelect:(parts:number[])=>void;
}){
  const [open,setOpen]=useState<number|null>(null),[note,setNote]=useState(''),[keepLocked,setKeepLocked]=useState(true),[rewriting,setRewriting]=useState(false),[error,setError]=useState('');
  const parts=view.parts;
  if(!parts.length)return <p className="dr-muted">{view.state==='running'?'Writing the plan.':'No plan yet.'}</p>;
  const characters=view.cast?.characters||[];
  const speakers=view.analysis?.speakers||[];
  const length=parts[parts.length-1].end-parts[0].start;
  const rendered=parts.some(p=>p.takes.some(t=>t.status==='succeeded'));
  const toggle=(index:number,on:boolean)=>onSelect(on?[...selected,index]:selected.filter(i=>i!==index));
  async function border(index:number,end:number){setError('');try{await onBorder(index,end);}catch(e){setError((e as Error).message);}}
  async function rewrite(){setRewriting(true);setError('');try{await onRewrite(note.trim(),keepLocked);setNote('');}catch(e){setError((e as Error).message);}finally{setRewriting(false);}}
  return <div className="dr-refs">
    {planOutOfDate(view)?<div className="dr-banner dr-warn">The plan is out of date. Write the plan again to use your changes.</div>:null}
    <p className="dr-muted">{[clock(length),`${parts.length} parts`,view.estimate&&view.state==='waiting'?renderTime(view.estimate.gpu_seconds):null].filter(Boolean).join(' · ')}</p>
    <Timeline parts={parts} open={open} onOpen={index=>setOpen(open===index?null:index)} editable={editable} busy={busy} onBorder={border}/>
    {error?<p role="alert" className="message error">{error}</p>:null}
    {rendered&&view.final.state!=='ready'?<details className="disclosure"><summary>Preview so far</summary><div className="details-body">
      <video className="dr-player" controls preload="none" src={`/api/director/projects/${view.id}/preview?r=${mediaKey(view)}`}/></div></details>:null}
    <div className="dr-parts">{parts.map(part=><div className="dr-part" key={part.index}>
      <header>
        <input type="checkbox" aria-label={`Select part ${part.index+1}`} checked={selected.includes(part.index)} onChange={e=>toggle(part.index,e.target.checked)}/>
        <button type="button" className="dr-open" aria-expanded={open===part.index} onClick={()=>setOpen(open===part.index?null:part.index)}>
          <strong>Part {part.index+1}</strong><span className="dr-muted">{clock(part.start)} to {clock(part.end)}</span>
          <span className="dr-grow dr-part-line" dir="auto">{part.section?`${part.section} · `:''}{part.writer_prompt.slice(0,90)}</span>
        </button>
        {part.locked?<span className="dr-muted">Locked</span>:null}
        {part.needs_rewrite?<span className="dr-check-this">Needs rewriting</span>:part.outdated?<span className="dr-check-this">Changed</span>:null}
        {busy.has(part.index)||busy.has(-1)?<span className="vs-spinner" aria-label="Writing"/>:null}
        <span className={`dr-state dr-state-${part.state}`}>{stateText(part)}</span>
      </header>
      {open===part.index?<PartCard part={part} characters={characters} speakers={speakers} editable={editable} busy={busy.has(part.index)||busy.has(-1)} actions={actions}/>:null}
    </div>)}</div>
    {editable?<details className="disclosure"><summary>Write the plan again</summary><div className="details-body dr-refs">
      <textarea className="dr-input" dir="auto" aria-label="Note for the new plan" placeholder="What to change (optional)" value={note} onChange={e=>setNote(e.target.value)}/>
      <div className="dr-row"><label className="checkbox-label"><input type="checkbox" checked={keepLocked} onChange={e=>setKeepLocked(e.target.checked)}/>Keep locked parts</label>
        <span className="dr-grow"/><button type="button" className="button secondary" disabled={rewriting||busy.size>0} onClick={()=>void rewrite()}>Write the plan again</button></div>
    </div></details>:null}
  </div>;
}
