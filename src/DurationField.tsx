import {useEffect,useState} from 'react';
import {SettingLabel} from './SettingLabel';
import {partCount,snapFrames,type FrameRange} from './videoModels';
import './duration-field.css';

/** Video length: a slider on the model's frame grid and a seconds box. A length over one pass of the model shows
 * its number of parts. The slider reaches past range.max when the length follows an audio file that is longer. */
export function DurationField({id,frames,range,onChange,defaultFrames,fps=24,disabled=false}:{id:string;frames:number;range:FrameRange;onChange:(frames:number)=>void;defaultFrames:number;fps?:number;disabled?:boolean}){
  const seconds=(value:number)=>(value/fps).toFixed(1);
  const [draft,setDraft]=useState(seconds(frames));
  useEffect(()=>setDraft(seconds(frames)),[frames,fps]);
  // The box always goes back to the real length: a typed number can land on the length that is already set.
  const set=(next:number)=>{setDraft(seconds(next));if(next!==frames)onChange(next);};
  const commit=()=>{const value=Number(draft);set(Number.isFinite(value)&&value>0?snapFrames(Math.round(value*fps),range):frames);};
  const parts=partCount(frames,range),top=Math.max(range.max,frames);
  return <div className="field duration-field">
    <SettingLabel htmlFor={id} label="Duration" value={`${seconds(defaultFrames)} s`} onReset={()=>onChange(defaultFrames)} disabled={disabled}>Duration</SettingLabel>
    <div className="duration-row">
      <input id={id} type="range" min={range.min} max={top} step={range.step} value={frames} disabled={disabled} onChange={e=>onChange(snapFrames(Number(e.target.value),range,top))}/>
      <input type="number" aria-label="Duration in seconds" min={seconds(range.min)} max={seconds(top)} step={.1} value={draft} disabled={disabled} onChange={e=>setDraft(e.target.value)} onBlur={commit} onKeyDown={e=>{if(e.key==='Enter'){e.preventDefault();commit();}else if(e.key==='ArrowUp'||e.key==='ArrowDown'){e.preventDefault();set(snapFrames(frames+(e.key==='ArrowUp'?range.step:-range.step),range));}}}/>
      <span>s</span>
    </div>
    <small>{frames} frames{parts>1?` · ${parts} parts`:''}</small>
  </div>;
}
