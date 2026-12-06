import {useEffect,useState} from 'react';
import type {Api} from '../ModelSettings';
import type {AudioTools,LineView,ProjectView,Section,SectionLabel,SpeakersBody,Voice} from './directorTypes';
import {analysisSteps,clock,sizeText} from './directorState';

const LABELS:SectionLabel[]=['intro','verse','pre_chorus','chorus','bridge','solo','instrumental','outro','segment','act'];
const COLORS=['#cfdcfb','#fbe0c2','#d6f0dc','#f3d1e8','#e3dcfb','#d4eef2'];
const SPEAKER_COLORS=['#3157c9','#b5531a','#1d7a46','#a3277c','#5b3fc4','#16707f'];
const label=(value:string)=>value.replace('_',' ').replace(/^./,c=>c.toUpperCase());

function Waveform({api,audio,duration,sections,lines,speakers}:{api:Api;audio:string;duration:number;sections:Section[];lines:LineView[];speakers:string[]}){
  const [peaks,setPeaks]=useState<number[]>([]);
  useEffect(()=>{let alive=true;api(`/api/audio-uploads/${audio}/peaks?buckets=600`).then(r=>{if(alive)setPeaks(r.peaks||[]);}).catch(()=>{});return()=>{alive=false;};},[api,audio]);
  const at=(t:number)=>`${Math.max(0,Math.min(100,t/duration*100))}%`;
  return <div className="dr-refs">
    <svg className="dr-wave" viewBox={`0 0 ${Math.max(1,peaks.length)} 100`} preserveAspectRatio="none" role="img" aria-label="Waveform">
      {peaks.map((p,i)=><rect key={i} x={i} width={0.8} y={50-p*48} height={Math.max(1,p*96)} fill="#8b7bd8"/>)}
      {lines.map(line=><rect key={line.id} x={line.start/duration*peaks.length} width={Math.max(0.5,(line.end-line.start)/duration*peaks.length)} y={96} height={4}
        fill={line.speaker?SPEAKER_COLORS[Math.max(0,speakers.indexOf(line.speaker))%SPEAKER_COLORS.length]:'#c9c7d6'}/>)}
    </svg>
    {sections.length?<div className="dr-band" aria-label="Sections">{sections.map((s,i)=><span key={i} title={`${label(s.label)} ${clock(s.start)} to ${clock(s.end)}`}
      style={{left:at(s.start),width:`calc(${at(s.end)} - ${at(s.start)})`,background:COLORS[i%COLORS.length]}}>{label(s.label)}</span>)}</div>:null}
  </div>;
}

export function AnalysisPanel({api,view,tools,editable,onSpeakers,onSections,onSpeakerMap,onInstall}:{
  api:Api;view:ProjectView;tools:AudioTools|null;editable:boolean;onSpeakers:(body:SpeakersBody)=>Promise<void>;
  onSections:(sections:Section[])=>Promise<void>;onSpeakerMap:(speaker:string,character:string)=>Promise<void>;onInstall:()=>void;
}){
  const analysis=view.analysis;
  const [sections,setSections]=useState<Section[]>(analysis?.structure||[]);
  const [apart,setApart]=useState<string[]>([]);
  const [names,setNames]=useState<Record<string,string>>({});
  useEffect(()=>{setSections(analysis?.structure||[]);},[view.analysis_revision,analysis?.structure.length]);
  const steps=analysisSteps(view);
  const speakers=analysis?.speakers||[];
  const sung=(analysis?.lines||[]).some(line=>line.voice);
  const characters=view.cast?.characters||[];
  const play=(url:string)=>{void new Audio(url).play().catch(()=>{});};
  const sectionsChanged=JSON.stringify(sections)!==JSON.stringify(analysis?.structure||[]);
  return <>
    {view.state==='running'||!analysis?<ul className="dr-substeps">{steps.map(step=><li key={step.label} className={step.state==='waiting'?'dr-waiting':''}>
      {step.state==='done'?<span className="dr-check" aria-hidden="true">✓</span>:step.state==='running'?<span className="vs-spinner" aria-hidden="true"/>:<span aria-hidden="true">·</span>}
      {step.label}{step.state==='done'?<span className="sr-only"> (done)</span>:step.state==='running'?<span className="sr-only"> (running)</span>:null}</li>)}</ul>:null}
    {view.input.audio&&tools&&!tools.ready?<div className="dr-banner dr-row"><span className="dr-grow">{tools.installing?`Installing voice separation${tools.progress?.total_bytes?`: ${Math.round(tools.progress.done_bytes/tools.progress.total_bytes*100)}%`:''}`:'Voice separation is not installed.'}</span>
      {!tools.installing?<button type="button" className="button secondary" onClick={onInstall}>Install ({sizeText(tools.install_bytes)})</button>:<span className="vs-spinner" aria-hidden="true"/>}</div>:null}
    {analysis?<>
      <p className="dr-muted">{[analysis.duration?clock(analysis.duration):null,analysis.bpm?`${analysis.bpm.toFixed(1)} bpm`:null,analysis.language].filter(Boolean).join(' · ')}</p>
      {view.input.audio&&analysis.duration?<Waveform api={api} audio={view.input.audio.upload_id} duration={analysis.duration} sections={analysis.structure} lines={analysis.lines} speakers={speakers.map(s=>s.id)}/>:null}
      {speakers.length?<table className="dr-table"><thead><tr><th>Name</th><th>Voice</th><th>Seconds</th><th>Lines</th><th><span className="sr-only">Sample</span></th><th>Character</th></tr></thead><tbody>
        {speakers.map(s=><tr key={s.id}>
          <td><input aria-label={`Name of ${s.id}`} value={names[s.id]??s.name} disabled={!editable} onChange={e=>setNames(n=>({...n,[s.id]:e.target.value}))}
            onBlur={()=>{if(names[s.id]!==undefined&&names[s.id]!==s.name)void onSpeakers({renames:{[s.id]:names[s.id]}});}}/>{s.check?<span className="dr-check-this"> Check this</span>:null}</td>
          <td>{s.voice||'from the words only'}</td><td>{s.seconds.toFixed(1)}</td><td>{s.lines}</td>
          <td>{s.sample_url?<button type="button" className="text-button" aria-label={`Play ${s.name}`} onClick={()=>play(s.sample_url!)}><span aria-hidden="true">▶</span></button>:null}</td>
          <td><select aria-label={`Character of ${s.name}`} value={s.character||''} disabled={!editable||!characters.length} onChange={e=>void onSpeakerMap(s.id,e.target.value)}>
            <option value="">None</option>{characters.map(c=><option key={c.id} value={c.id}>{c.name}</option>)}</select></td>
        </tr>)}</tbody></table>:null}
      {view.suggestions.speaker_merges.filter(m=>!apart.includes(`${m.from}>${m.into}`)).map(m=>{
        const from=speakers.find(s=>s.id===m.from)?.name||m.from,into=speakers.find(s=>s.id===m.into)?.name||m.into;
        return <div className="dr-banner dr-row" key={`${m.from}>${m.into}`}><span className="dr-grow">{from}: same person as {into}?{m.why?<span className="dr-muted"> {m.why}</span>:null}</span>
          <button type="button" className="button secondary" disabled={!editable} onClick={()=>void onSpeakers({merges:[{from:m.from,into:m.into}]})}>Merge</button>
          <button type="button" className="text-button" onClick={()=>setApart(a=>[...a,`${m.from}>${m.into}`])}>Keep apart</button></div>;})}
      {analysis.lines.length?<details className="disclosure"><summary>Transcript <span>{analysis.lines.length} lines</span></summary><div className="details-body">
        <table className="dr-table"><tbody>{analysis.lines.map(line=><tr key={line.id}>
          <td><button type="button" className="text-button" aria-label={`Play line at ${clock(line.start)}`} onClick={()=>play(`/api/director/projects/${view.id}/lines/${line.id}/audio`)}>{clock(line.start)}</button></td>
          <td><select aria-label={`Speaker at ${clock(line.start)}`} value={line.speaker||''} disabled={!editable} onChange={e=>void onSpeakers({line_speaker:[{line:line.id,speaker:e.target.value}]})}>
            {!line.speaker?<option value="">Nobody</option>:null}{speakers.map(s=><option key={s.id} value={s.id}>{s.name}</option>)}</select></td>
          <td dir="auto" className="dr-grow">{line.text}</td>
          {sung?<td><select aria-label={`Voice at ${clock(line.start)}`} value={line.voice||'lead'} disabled={!editable} onChange={e=>void onSpeakers({line_voice:[{line:line.id,voice:e.target.value as Voice}]})}>
            <option value="lead">Lead</option><option value="choir">Choir</option><option value="both">Both</option></select></td>:null}
        </tr>)}</tbody></table></div></details>:null}
      {sections.length?<details className="disclosure"><summary>Sections <span>{sections.length}</span></summary><div className="details-body dr-refs">
        {sections.map((s,i)=><div className="dr-row" key={i}>
          <select aria-label={`Section ${i+1}`} className="dr-input" value={s.label} disabled={!editable} onChange={e=>setSections(list=>list.map((x,j)=>j===i?{...x,label:e.target.value as SectionLabel}:x))}>
            {LABELS.map(l=><option key={l} value={l}>{label(l)}</option>)}</select>
          <input aria-label={`Start of section ${i+1}`} className="dr-input" type="number" step="0.01" min="0" value={s.start} disabled={!editable} onChange={e=>setSections(list=>list.map((x,j)=>j===i?{...x,start:Number(e.target.value)}:x))}/>
          <input aria-label={`End of section ${i+1}`} className="dr-input" type="number" step="0.01" min="0" value={s.end} disabled={!editable} onChange={e=>setSections(list=>list.map((x,j)=>j===i?{...x,end:Number(e.target.value)}:x))}/>
        </div>)}
        {editable&&sectionsChanged?<div className="dr-row"><button type="button" className="button secondary" onClick={()=>void onSections(sections)}>Save sections</button>
          <button type="button" className="text-button" onClick={()=>setSections(analysis.structure)}>Undo</button></div>:null}
      </div></details>:null}
    </>:null}
  </>;
}
