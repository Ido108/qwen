import {useCallback,useEffect,useRef,useState} from 'react';
import type {Api,ModelState} from './ModelSettings';
import type {QueueState} from './JobQueue';
import type {VideoLibraryData} from './VideoImageLibrary';
import type {AudioTools,CharacterPatch,CreatedProject,DirectorSettings,PartBody,ProjectState,ProjectSummary,ProjectView,Section,SpeakersBody} from './director/directorTypes';
import {DRAFT_KEY,changedSinceFilm,clock,pageState,pollDelay,type PanelKey} from './director/directorState';
import {EMPTY_DRAFT,InputsPanel,type Draft} from './director/InputsPanel';
import {StepList} from './director/StepList';
import {AnalysisPanel} from './director/AnalysisView';
import {CastTable} from './director/CastTable';
import {PartsTable} from './director/PartsTable';
import {ChatBox} from './director/ChatBox';
import {FinalView} from './director/FinalView';
import type {PartActions} from './director/PartCard';
import './video-studio.css';
import './director/director.css';

const OPEN_KEY='qwen-director-open-v1';
const STATE_TEXT:Record<ProjectState,string>={draft:'Not started',running:'Working',waiting:'Waiting for you',blocked:'Needs you',paused:'Paused',done:'Ready',failed:'Stopped',cancelled:'Cancelled'};
const json=(body:unknown):RequestInit=>({method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
const send=(method:string,body:unknown):RequestInit=>({method,headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
function loadDraft():Draft{try{return {...EMPTY_DRAFT,...JSON.parse(localStorage.getItem(DRAFT_KEY)||'{}')};}catch{return EMPTY_DRAFT;}}
const fromView=(view:ProjectView):Draft=>({title:view.input.title,brief:view.input.brief,audio:view.input.audio,exact_words:view.input.exact_words,
  references:view.input.references,format:view.input.format,options:view.input.options});

export function DirectorTab({api,visible,models,queue,onQueued,library,openProject,onConnect,openSettings,connected=null}:{
  api:Api;visible:boolean;models:ModelState|null;queue:QueueState;onQueued:()=>void;library:VideoLibraryData;
  /** A project made elsewhere (Character reference "Plan every part") to show. */
  openProject:{id:string;key:number}|null;onConnect:()=>void;openSettings:()=>void;connected?:boolean|null;
}){
  const [draft,setDraft]=useState<Draft>(loadDraft);
  const [projectId,setProjectId]=useState<string|null>(()=>localStorage.getItem(OPEN_KEY));
  const [view,setView]=useState<ProjectView|null>(null);
  const [form,setForm]=useState<Draft|null>(null);
  const [projects,setProjects]=useState<ProjectSummary[]|null>(null);
  const [panel,setPanel]=useState<PanelKey|null>(null);
  const [settings,setSettings]=useState<DirectorSettings|null>(null),[tools,setTools]=useState<AudioTools|null>(null);
  const [selected,setSelected]=useState<number[]>([]),[keyFocus,setKeyFocus]=useState(0);
  const [working,setWorking]=useState(false),[error,setError]=useState('');
  const revision=useRef<number|null>(null),patchTimer=useRef<number>(0),wake=useRef<()=>void>(()=>{});

  useEffect(()=>{localStorage.setItem(DRAFT_KEY,JSON.stringify(draft));},[draft]);
  useEffect(()=>{if(projectId)localStorage.setItem(OPEN_KEY,projectId);else localStorage.removeItem(OPEN_KEY);},[projectId]);
  useEffect(()=>{if(openProject)open(openProject.id);},[openProject]);

  const refreshList=useCallback(()=>api('/api/director/projects').then(r=>setProjects(r.projects)).catch(()=>setProjects([])),[api]);
  useEffect(()=>{if(visible&&!projectId)void refreshList();},[visible,projectId,refreshList]);
  useEffect(()=>{if(visible&&!settings)api('/api/director/settings').then(setSettings).catch(()=>{});},[visible]);

  // The project: fetched again only when its revision changed (a 204 has no body, so no revision).
  useEffect(()=>{
    if(!visible||!projectId)return;
    let alive=true,timer=0;
    const poll=async()=>{
      window.clearTimeout(timer);
      let next:ProjectView|null=null;
      try{
        const answer=await api(`/api/director/projects/${projectId}${revision.current!=null?`?since_revision=${revision.current}`:''}`);
        if(!alive)return;
        if(answer&&typeof answer.revision==='number'){next=answer;revision.current=answer.revision;setView(answer);}
      }catch(e){
        if(!alive)return;
        if(/not saved|not found/i.test((e as Error).message)){setProjectId(null);setView(null);revision.current=null;return;}
      }
      timer=window.setTimeout(poll,pollDelay(next??viewRef.current));
    };
    wake.current=()=>{void poll();};
    void poll();
    return ()=>{alive=false;window.clearTimeout(timer);wake.current=()=>{};};
  },[api,visible,projectId]);
  const viewRef=useRef<ProjectView|null>(null);viewRef.current=view;

  const audioSet=!!view?.input.audio;
  useEffect(()=>{
    if(!visible||!audioSet)return;
    let alive=true,timer=0;
    const load=()=>api('/api/director/audio-tools').then((t:AudioTools)=>{if(!alive)return;setTools(t);if(t.installing)timer=window.setTimeout(load,3000);}).catch(()=>{});
    void load();
    return ()=>{alive=false;window.clearTimeout(timer);};
  },[api,visible,audioSet,tools?.installing]);

  const page=pageState(view,connected);
  useEffect(()=>{setPanel(null);},[page.key,projectId]);
  useEffect(()=>{setForm(null);setSelected([]);},[projectId]);
  const shown=panel??page.panel;

  function open(id:string|null){revision.current=null;setView(null);setProjectId(id);setError('');}
  const refresh=()=>{revision.current=null;wake.current();};

  async function act(task:()=>Promise<unknown>){
    setWorking(true);setError('');
    try{await task();refresh();}catch(e){setError((e as Error).message);}finally{setWorking(false);}
  }
  const url=`/api/director/projects/${projectId}`;

  async function make(){
    const body={...draft,title:draft.title.trim()||draft.brief.trim().slice(0,60)};
    const created:CreatedProject=await api('/api/director/projects',json(body));
    await api(`/api/director/projects/${created.id}/run`,json({}));
    setDraft(EMPTY_DRAFT);open(created.id);onQueued();
  }

  function unblock(){
    const reason=view?.blocked?.reason;
    if(reason==='connect_llm')return onConnect();
    if(reason==='elevenlabs_key')return setKeyFocus(Date.now());
    if(reason==='app_rendering_cloud')return openSettings();
    if(reason==='audio_tools')return void act(()=>api('/api/director/audio-tools/install',json({})).then(()=>setTools(t=>t&&{...t,installing:true})));
    return void act(()=>api(`${url}/run`,json({})));
  }

  function main(){
    const button=page.main;if(!button)return;
    if(button.action==='connect')return onConnect();
    if(button.action==='unblock')return unblock();
    if(button.action==='make')return void act(()=>view?.state==='draft'?api(`${url}/run`,json({})):make());
    if(button.action==='pause')return void act(()=>api(`${url}/pause`,json({})));
    if(button.action==='approve')return void act(()=>api(`${url}/approve`,json({gate:button.gate})));
    return void act(()=>api(`${url}/run`,json({})));
  }

  // The form of an open project: what can change is saved after a short pause in typing.
  function change(patch:Partial<Draft>){
    if(!view){setDraft(d=>({...d,...patch}));return;}
    const next={...(form??fromView(view)),...patch};setForm(next);
    window.clearTimeout(patchTimer.current);
    patchTimer.current=window.setTimeout(()=>{
      api(url,send('PATCH',{title:next.title,brief:next.brief,exact_words:next.exact_words,options:next.options}))
        .then((v:ProjectView)=>{revision.current=v.revision;setView(v);}).catch(e=>setError((e as Error).message));
    },700);
  }

  const put=(path:string,body:unknown)=>api(`${url}${path}`,send('PUT',body)).then(()=>refresh());
  const post=(path:string,body:unknown)=>api(`${url}${path}`,json(body)).then(()=>refresh());
  const actions:PartActions={
    save:(index,body:PartBody)=>put(`/parts/${index}`,body),
    note:(index,text)=>post('/messages',{text,parts:[index]}),
    rerender:index=>post(`/parts/${index}/rerender`,{}),
    choose:(index,take)=>post(`/parts/${index}/choose`,{take}),
    accept:(index,take)=>post(`/parts/${index}/accept`,{take}),
  };
  const busy=new Set<number>(view?.state==='running'&&['story','write'].includes(view.activity?.step||'')?[-1]:[]);
  const editable=!!view&&(view.state!=='running'||page.key==='running_render');
  const button=page.main;

  return <main className="video-studio dr-page" hidden={!visible}>
    <div className="vs-grid"><div className="vs-controls"><div className="vs-scroll">
      <InputsPanel api={api} library={library} models={models} form={view?(form??fromView(view)):draft} onChange={change} readOnly={page.formReadOnly}
        created={!!view} settings={settings} onSettings={body=>api('/api/director/settings',send('PUT',body)).then(setSettings)} keyFocus={keyFocus} onConnect={onConnect}/>
    </div>
    <div className="vs-action">
      {error?<div className="message error" role="alert"><span>{error}</span><button className="icon-button" onClick={()=>setError('')} aria-label="Dismiss error">×</button></div>:null}
      <div className="vs-action-row"><span className="vs-summary">{view?STATE_TEXT[view.state]:draft.audio?'Your audio is set':'Add your audio or describe the video'}
        {view?.activity?.text&&view.state==='running'?<small>{view.activity.text}</small>:null}</span>
        {view&&['running','waiting','paused','blocked','failed'].includes(view.state)?<button className="text-button" disabled={working} onClick={()=>void act(()=>api(`${url}/cancel`,json({cancel_jobs:true})))}>Cancel</button>:null}
        {button?<button className="button primary vs-submit" disabled={working||!button.enabled||(button.action==='make'&&!view&&!draft.audio&&!draft.brief.trim())} onClick={main}>
          {working?<span className="train-spinner" aria-hidden="true"/>:null}{button.label}</button>:null}
      </div>
    </div></div>
    <section className="panel vs-result">
      <div className="section-heading"><h2>{view?view.title||'Untitled':'Your videos'}</h2>
        {projectId?<button type="button" className="text-button" onClick={()=>open(null)}>Your videos</button>:null}</div>
      {page.banner?<div className={`dr-banner${view?.state==='blocked'||view?.state==='failed'?' dr-warn':''}`} role="status">{page.banner}</div>:null}
      {view?<StepList view={view} panel={shown} onPanel={setPanel}/>:null}
      {projectId&&!view?<div className="dr-row"><span className="vs-spinner" aria-hidden="true"/><span>Opening the project</span></div>
      :!view?(projects===null?null:projects.length?<div className="dr-projects">{projects.map(p=><button type="button" key={p.id} className="dr-project" onClick={()=>open(p.id)}>
          {p.poster_url?<img src={p.poster_url} alt=""/>:<span className="dr-poster"/>}
          <div><strong dir="auto">{p.title||'Untitled'}</strong><span>{[p.duration?clock(p.duration):null,STATE_TEXT[p.state],p.progress.total?`${p.progress.done}/${p.progress.total}`:null].filter(Boolean).join(' · ')}</span></div>
        </button>)}</div>:<div className="video-empty"><strong>Your videos will appear here</strong></div>)
      :shown==='empty'?<div className="video-empty"><strong>Nothing made yet</strong></div>
      :shown==='analysis'?<AnalysisPanel api={api} view={view} tools={tools} editable={editable} onInstall={()=>void act(()=>api('/api/director/audio-tools/install',json({})).then(()=>setTools(t=>t&&{...t,installing:true})))}
          onSpeakers={(body:SpeakersBody)=>put('/speakers',body).catch(e=>setError((e as Error).message))}
          onSections={(sections:Section[])=>put('/sections',{sections}).catch(e=>setError((e as Error).message))}
          onSpeakerMap={(speaker,character)=>put('/cast',{characters:[],speaker_map:{[speaker]:character}}).catch(e=>setError((e as Error).message))}/>
      :shown==='cast'?<CastTable view={view} editable={editable} onSave={(patch:CharacterPatch)=>put('/cast',{characters:[patch]})}/>
      :shown==='plan'?<>
          <PartsTable view={view} editable={editable} busy={busy} actions={actions} selected={selected} onSelect={setSelected}
            onBorder={(index,end)=>post(`/parts/${index}/border`,{end})} onRewrite={(note,keepLocked)=>post('/plan/rewrite',{note,keep_locked:keepLocked})}/>
          {view.parts.length?<ChatBox chat={view.chat} selected={selected} disabled={busy.size>0}
            onSend={(text,parts)=>post('/messages',{text,parts}).then(()=>setSelected([]))}/>:null}
        </>
      :<>
          <FinalView view={view} onShowInFolder={()=>void api(`${url}/show-in-folder`,json({})).catch(e=>setError((e as Error).message))}/>
          {view.state==='done'&&changedSinceFilm(view)?<p className="dr-muted">Build again to join the changed parts.</p>:null}
        </>}
      {queue.paused&&view?.state==='running'?<p className="dr-muted">The queue is paused.</p>:null}
    </section></div>
  </main>;
}
