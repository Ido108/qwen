import type {ReactNode} from 'react';
import type {PortraitField,PortraitGroup,PortraitSettings,PortraitValue} from './portraitControls';

/** More options for one select (the paid models of a page), picked by their own value. */
export type ExtraOptions={key:string;options:ReactNode;onPick:(value:string)=>void};

function Field({field,value,onChange,prefix,extra}:{field:PortraitField;value:PortraitValue;onChange:(value:PortraitValue)=>void;prefix:string;extra?:ExtraOptions}){
  const id=`${prefix}-${field.key}`;
  const hint=field.hint?<small>{field.hint}</small>:null;
  if(field.type==='checkbox')return <div className="field portrait-check"><label className="checkbox-label"><input id={id} type="checkbox" checked={value===true} onChange={e=>onChange(e.target.checked)}/>{field.label}</label>{hint}</div>;
  if(field.type==='select'){
    const options=field.options||[];
    const index=Math.max(0,options.findIndex(([option])=>option===value));
    return <div className="field"><label htmlFor={id}>{field.label}</label><select id={id} value={index} onChange={e=>extra?.key===field.key&&!/^\d+$/.test(e.target.value)?extra.onPick(e.target.value):onChange(options[Number(e.target.value)][0])}>{options.map(([option,label],i)=><option key={String(option)} value={i}>{label}</option>)}{extra?.key===field.key?extra.options:null}</select>{hint}</div>;
  }
  return <div className="field"><label htmlFor={id}>{field.label}</label><input id={id} type="number" min={field.min} max={field.max} step={field.step} value={value===null||value===undefined?'':Number(value)} onChange={e=>{const next=e.target.valueAsNumber;if(Number.isFinite(next))onChange(Math.min(field.max??next,Math.max(field.min??next,next)));}}/>{hint}</div>;
}

export function PortraitGroupFields({group,settings,onChange,prefix,extra}:{group:PortraitGroup;settings:PortraitSettings;onChange:(key:string,value:PortraitValue)=>void;prefix:string;extra?:ExtraOptions}){
  const fields=group.fields.filter(field=>!field.hidden);
  if(group.hidden||!fields.length)return null;
  return <>{group.description?<p className="portrait-group-note">{group.description}</p>:null}<div className="portrait-fields">{fields.map(field=><Field key={field.key} field={field} prefix={prefix} extra={extra} value={settings[field.key]??field.value} onChange={value=>onChange(field.key,value)}/>)}</div></>;
}

/** Main groups as panels, the other groups in one Advanced settings disclosure. */
export function PortraitFields({groups,settings,onChange,prefix,skip=[],extra}:{groups:PortraitGroup[];settings:PortraitSettings;onChange:(key:string,value:PortraitValue)=>void;prefix:string;skip?:string[];extra?:ExtraOptions}){
  const shown=groups.filter(group=>!group.hidden&&!skip.includes(group.title)&&group.fields.some(field=>!field.hidden));
  const main=shown.filter(group=>group.primary),advanced=shown.filter(group=>!group.primary);
  const values=advanced.flatMap(group=>group.fields).filter(field=>!field.hidden&&field.type!=='checkbox').slice(0,2).map(field=>{const value=settings[field.key]??field.value;return `${field.label}: ${field.type==='select'?String(field.options?.find(([option])=>option===value)?.[1]??value).split(/[:(]/)[0].trim():value}`;}).join(' · ');
  return <>
    {main.map(group=><section key={group.title} className="panel vs-panel portrait-panel"><div className="section-heading"><h2>{group.title}</h2></div><PortraitGroupFields group={group} settings={settings} onChange={onChange} prefix={prefix} extra={extra}/></section>)}
    {advanced.length?<details className="disclosure portrait-advanced"><summary>Advanced settings <small className="summary-hint">{values}</small></summary><div className="details-body">
      {advanced.map(group=><div key={group.title} className="portrait-advanced-group">{advanced.length>1?<h3>{group.title}</h3>:null}<PortraitGroupFields group={group} settings={settings} onChange={onChange} prefix={prefix} extra={extra}/></div>)}
    </div></details>:null}
  </>;
}
