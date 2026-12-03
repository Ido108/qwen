import {useEffect,useLayoutEffect,useRef,useState} from 'react';
import type {Api,ModelState,SamplingProfile,CivitaiDownload} from './ModelSettings';

type Preview={url:string;type:string;nsfw_level:number};
type Card={id:number|string;problem?:string|null;note?:string|null;name:string;type:string;creator:string;downloads:number;likes:number;preview:Preview|null;versions:{id:number;name:string;base_model?:string;variant?:'standard'|'turbo'|'unknown'}[];installed:boolean};
type FileInfo={id:number;name:string;installed_as?:string;in_app?:{id:string;title:string;where:string}|null;base_model?:string;type:string;bytes:number;format:string;precision:string;primary:boolean;family?:string;modes?:string[];generation_defaults?:SamplingProfile;supported?:boolean;problem?:string|null;turbo_hint?:boolean;turbo_known?:boolean;author_settings?:Version['author_settings']};
type Version={id:number;name:string;base_model:string;problem?:string|null;ltx_variant?:'dev'|'distilled'|null;generation_defaults?:SamplingProfile;area:'image'|'video'|null;supported:boolean;trained_words:string[];description:string;files:FileInfo[];default_file:number|null;suggested_strength:number|null;turbo_hint:boolean;turbo_known?:boolean;turbo_source?:'tag'|'name'|'page'|'model name'|null;author_settings?:{steps:number;cfg?:number;sampler?:string;scheduler?:string;quote:string}|null;vae_hint?:string|null;images:Preview[]};
type Arch='qwen'|'krea'|'zimage'|'flux3'|'moss';
/** The image architecture of a Civitai base model, its name, and its word for the non-Turbo type. */
const archOf=(base?:string):Arch=>base?.startsWith('Flux.3 Klein')?'flux3':base?.startsWith('MOSS')?'moss':base?.startsWith('Krea 2')?'krea':base?.startsWith('ZImage')?'zimage':'qwen';
const archName={flux3:'FLUX.3 Klein',qwen:'Qwen-Image-2.1',krea:'Krea 2',zimage:'Z-Image',moss:'MOSS Image'} as const;
const standardWord={flux3:'Base',qwen:'Standard',krea:'Raw',zimage:'Base',moss:'SFT or Base'} as const;
/** The architecture a Civitai base model tag names, for every architecture the app runs (images and video). */
const baseName=(base?:string)=>base?.startsWith('Flux.3 Klein')?'FLUX.3 Klein':base?.startsWith('MOSS')?'MOSS Image':base?.startsWith('LTX')?'LTX 2.5':base==='MiniMax H3'?'MiniMax H3':base?.startsWith('Krea')?'Krea 2':base?.startsWith('ZImage')?'Z-Image':base?.startsWith('Qwen')?'Qwen-Image-2.1':base||'Unknown model';
/** Architecture and type of an image checkpoint version, as one label: "Krea 2 Turbo", "Z-Image Base". */
const typeLabel=(base:string|undefined,variant:'standard'|'turbo'|'unknown'|undefined)=>`${archName[archOf(base)]} ${variant==='turbo'?(archOf(base)==='flux3'?'Distilled':'Turbo'):variant==='unknown'?'(type not stated)':standardWord[archOf(base)]}`;
/** Steps, CFG and sampler for a version: the page's values, then the defaults for what the page does not say. */
function settingsText(a:Version['author_settings'],arch:Arch,turbo:boolean){const name=(s:string)=>s.replace(/_/g,' ');const page=[a?.steps?`${a.steps} steps`:'',a?.cfg?`CFG ${a.cfg}`:'',a?.sampler?name(a.sampler)+(a.scheduler?` / ${name(a.scheduler)}`:''):a?.scheduler?name(a.scheduler):''].filter(Boolean);const own=arch!=='qwen';const preset=[a?.steps?'':`${arch==='flux3'?(turbo?16:50):turbo?8:arch==='krea'?52:arch==='zimage'?30:arch==='moss'?50:40} steps`,a?.cfg?'':own||turbo?`CFG ${turbo?1:arch==='flux3'?3.5:arch==='krea'?4.5:arch==='moss'?3:4}`:'CFG 2 with a negative prompt, else 1',a?.sampler?'':arch==='zimage'?'res multistep':'euler'].filter(Boolean);return [page.length?`${page.join(', ')} (from the page)`:'',preset.length?`${preset.join(', ')} (${own?archName[arch]:'app'} default)`:''].filter(Boolean).join('; ');}
function videoSettingsText(p:SamplingProfile|undefined,ltx?:string|null){
  if(ltx||p?.variant)return `8 steps, CFG 1, Euler ancestral. References, text or first frame: optional 2× refinement adds 3 steps. First and last frame: 8 steps, eta 0. Duration follows 8n+1 frames at 24 fps.`;
  if(!p)return 'Settings are not stated. Check the model page before selecting a file.';
  const range=p.steps_range?.join('-')||p.step_options?.join(' or ');const origin=p.field_sources?.steps;
  return `${p.steps} steps${range?` (author: ${range})`:''}, CFG ${p.cfg??1}, ${p.sampler?.replaceAll('_',' ')} / ${p.scheduler}. Shift ${p.video_shift} video / ${p.audio_shift} audio. ${p.scheduler_video_shift!=null&&p.scheduler_video_shift!==p.video_shift?`Sampling schedule shift ${p.scheduler_video_shift}/${p.scheduler_audio_shift}. `:''}${p.embedded_turbo?'Turbo included. ':''}${origin==='version'||origin==='model'?'Steps from the author.':origin==='attached_workflow'?'Steps from the author workflow.':origin==='examples'?'Steps from examples.':'Uses default steps; author does not state them.'} Unstated values use model defaults. 17n+5 frames at 24 fps; up to 1344 × 768 in this workflow.`;
}
type Details=Omit<Card,'versions'>&{description:string;url:string;versions:Version[];installed_versions:number[];gated?:boolean};
/** Where models come from. Hugging Face and ModelScope list only repos declaring the app's exact base models; every file header is checked before it is offered. */
type Source='civitai'|'huggingface'|'modelscope';
const sourceName={civitai:'Civitai',huggingface:'Hugging Face',modelscope:'ModelScope'} as const;
type HubEntry={hub?:{source:string;repo:string;path:string}};
const hubOf=(m:object)=>(m as HubEntry).hub;
const detailsPath=(source:Source,id:number|string)=>source==='civitai'?`/api/civitai/models/${id}`:`/api/hub/${source}/model?repo=${encodeURIComponent(String(id))}`;
type Account={connected:boolean;username:string;method:string};
export type InstalledItem={id:string;kind:string};

const gb=(bytes:number)=>bytes>=1e9?`${(bytes/1e9).toFixed(1)} GB`:`${Math.round(bytes/1e6)} MB`;
const count=(n:number)=>n>=1000?`${(n/1000).toFixed(n>=10000?0:1)}k`:String(n);

function Media({item,className,active=false}:{item?:Preview;className?:string;active?:boolean}){
  const [failed,setFailed]=useState(false);
  useEffect(()=>setFailed(false),[item?.url]);
  if(!item||failed)return <span className={`civitai-no-preview ${className||''}`}>Preview unavailable</span>;
  return item.type==='video'?<video key={item.url} className={className} src={item.url} muted loop autoPlay={active} controls={active} preload="metadata" playsInline onError={()=>setFailed(true)}/>:<img className={className} src={item.url} alt="" loading={active?'eager':'lazy'} decoding="async" onError={()=>setFailed(true)}/>;
}

/** Browse Civitai (civitai.red) for Qwen-Image-2.1, Krea 2, Z-Image and video LoRAs and models and add them to the app. */
export function CivitaiPage({api,visible,models,onUse}:{api:Api;visible:boolean;models:ModelState|null;onUse:(item:InstalledItem)=>void}){
  const [account,setAccount]=useState<Account|null>(null);const [login,setLogin]=useState<{state:string;user_code:string;url:string}|null>(null);
  const [keyMode,setKeyMode]=useState(false);const [key,setKey]=useState('');const [source,setSource]=useState<Source>('civitai');const [hfAccount,setHfAccount]=useState<{connected:boolean;external:boolean}|null>(null);
  const [kind,setKind]=useState<'LORA'|'Checkpoint'>('LORA');const [area,setArea]=useState<'image'|'video'>('image');const [sort,setSort]=useState('Most Downloaded');const [variant,setVariant]=useState<'all'|'standard'|'turbo'>('all');const [arch,setArch]=useState('all');const [total,setTotal]=useState<number|null>(null);const [indexing,setIndexing]=useState<number|null>(null);
  const [query,setQuery]=useState('');const [search,setSearch]=useState('');
  const [cards,setCards]=useState<Card[]>([]);const [cursor,setCursor]=useState<string|null>(null);
  const [loading,setLoading]=useState(false);const [error,setError]=useState('');
  const [open,setOpen]=useState<Details|null>(null);const [opening,setOpening]=useState<number|string>(0);const [openSource,setOpenSource]=useState<Source>('civitai');
  const latestDetails=useRef(0);
  useEffect(()=>{if(!visible){latestDetails.current++;setOpen(null);setOpening(0);}return()=>{latestDetails.current++;};},[visible]);
  // The account state is asked again every minute while the page is open, so an ended sign-in shows Connect.
  useEffect(()=>{if(!visible)return;const check=()=>api('/api/civitai/status').then(setAccount).catch(()=>{});check();const timer=setInterval(check,60000);return()=>clearInterval(timer);},[visible,api]);
  useEffect(()=>{if(visible&&source==='huggingface')api('/api/hub/huggingface/status').then(setHfAccount).catch(()=>{});},[visible,source,api]);
  useEffect(()=>{if(!visible)return;const timer=setTimeout(()=>setSearch(query),350);return()=>clearTimeout(timer);},[query,visible]);
  useEffect(()=>{if(!visible)return;if(/civitai\.(red|com)\/models\/\d+|huggingface\.co\/[\w.-]+\/[\w.-]+|modelscope\.(cn|ai)\/models\/[\w.-]+\/[\w.-]+/.test(search)){openLink(search);return;}load(true);},[visible,kind,sort,search,area,variant,arch,source]);
  useEffect(()=>{if(!visible||indexing===null)return;const timer=setTimeout(()=>load(true),2500);return()=>clearTimeout(timer);},[indexing,visible]);
  useEffect(()=>{if(!login)return;let alive=true;const timer=setInterval(async()=>{try{const next=await api(`/api/civitai/login/${login.state}`);if(!alive)return;
    if(next.status==='connected'){setAccount(next);setLogin(null);}else if(next.status!=='waiting'){setError(next.status==='denied'?'Sign-in was declined.':'Sign-in expired. Try again.');setLogin(null);}}catch{}},2000);
    return()=>{alive=false;clearInterval(timer);};},[login,api]);
  // Only the answer to the newest request fills the grid: an older, slower answer must not replace it.
  const latest=useRef(0);
  async function load(reset:boolean){
    const request=++latest.current;setLoading(true);setError('');
    try{const params=new URLSearchParams({kind,sort,query:search,area,variant,arch});if(!reset&&cursor)params.set('cursor',cursor);
      const page=await api(source==='civitai'?`/api/civitai/search?${params}`:`/api/hub/${source}/search?${params}`);if(request!==latest.current)return;setCards(old=>reset?page.items:[...old,...page.items.filter((c:Card)=>!old.some(o=>o.id===c.id))]);setCursor(page.next||null);setTotal(page.total??null);setIndexing(page.indexing?page.indexed:null);}
    catch(e){if(request===latest.current)setError((e as Error).message);}finally{if(request===latest.current)setLoading(false);}
  }
  async function show(id:number|string,from:Source=source){const request=++latestDetails.current;setOpening(id);setError('');try{const details=await api(detailsPath(from,id));if(request===latestDetails.current){setOpenSource(from);setOpen(details);}}catch(e){if(request===latestDetails.current)setError((e as Error).message);}finally{if(request===latestDetails.current)setOpening(0);}}
  async function openLink(link:string){const request=++latestDetails.current;latest.current++;setError('');const civitaiLink=/civitai\.(red|com)/.test(link);try{const target=await api(civitaiLink?'/api/civitai/resolve':'/api/hub/resolve',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({link})});if(request!==latestDetails.current)return;const from:Source=civitaiLink?'civitai':target.source;const id=civitaiLink?target.model_id:target.repo;setOpening(id);const details=await api(detailsPath(from,id));if(request!==latestDetails.current)return;setOpenSource(from);setOpen(details);setQuery('');}catch(e){if(request===latestDetails.current)setError((e as Error).message);}finally{if(request===latestDetails.current){setOpening(0);setLoading(false);}}}
  function closeDetails(){latestDetails.current++;setOpen(null);setOpening(0);}
  async function connect(){setError('');try{const flow=await api('/api/civitai/login',{method:'POST'});setLogin(flow);window.open(flow.url,'_blank','noopener,width=520,height=720');}catch(e){setError((e as Error).message);}}
  async function saveKey(){setError('');try{setAccount(await api('/api/civitai/key',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({key})}));setKey('');setKeyMode(false);}catch(e){setError((e as Error).message);}}
  async function disconnect(){setAccount(await api('/api/civitai/disconnect',{method:'POST'}));}
  async function saveHfToken(){setError('');try{setHfAccount(await api('/api/hub/huggingface/token',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({token:key})}));setKey('');setKeyMode(false);}catch(e){setError((e as Error).message);}}
  function chooseSource(next:Source){if(next===source)return;setSource(next);setCards([]);setCursor(null);setTotal(null);setIndexing(null);setKeyMode(false);setKey('');}
  return <main className="civitai-page" hidden={!visible}>
    <div className="civitai-top">
      <div><h1>{sourceName[source]}</h1><p>{source==='civitai'?'Find models and LoRAs for your images and videos.':'Only repos made for the models this app runs. Each file is checked before it is offered.'}</p></div>
      {source==='huggingface'?<div className="civitai-account">{keyMode?<div className="civitai-login"><input type="password" placeholder="Hugging Face token (hf_...)" value={key} onChange={e=>setKey(e.target.value)}/><button className="button primary" disabled={key.length<10} onClick={saveHfToken}>Save</button><button className="text-button" onClick={()=>setKeyMode(false)}>Cancel</button></div>
        :hfAccount?.connected?<><span className="connection-status connected">Token saved</span><button className="text-button" onClick={()=>api('/api/hub/huggingface/disconnect',{method:'POST'}).then(setHfAccount)}>Remove token</button></>
        :<><span className="muted">{hfAccount?.external?'Uses your Hugging Face login on this computer.':'No sign-in needed. A token is needed only for gated repos.'}</span>{hfAccount?.external?null:<button className="text-button" onClick={()=>setKeyMode(true)}>Add a token</button>}</>}</div>
      :source==='modelscope'?<div className="civitai-account"><span className="muted">No sign-in needed.</span></div>
      :<div className="civitai-account">{account?.connected?<><span className="connection-status connected"><span aria-hidden="true">✓</span>{account.username||'Connected'}</span><button className="text-button" onClick={disconnect}>Disconnect</button></>
        :login?<div className="civitai-login"><span className="spinner-ring" aria-hidden="true"/><span>Approve in the Civitai window. Code <b>{login.user_code}</b></span><a className="text-button" href={login.url} target="_blank" rel="noreferrer">Open again</a><button className="text-button" onClick={()=>setLogin(null)}>Cancel</button></div>
        :keyMode?<div className="civitai-login"><input type="password" placeholder="Civitai API key" value={key} onChange={e=>setKey(e.target.value)}/><button className="button primary" disabled={key.length<10} onClick={saveKey}>Save</button><button className="text-button" onClick={()=>setKeyMode(false)}>Cancel</button></div>
        :<><button className="button primary" onClick={connect}>Connect Civitai account</button><button className="text-button" onClick={()=>setKeyMode(true)}>Use an API key</button></>}</div>}
    </div>
    <div className="segmented civitai-source" role="tablist" aria-label="Model source" style={{marginTop:14}}>{(['civitai','huggingface','modelscope'] as const).map(id=><button key={id} role="tab" aria-selected={source===id} onClick={()=>chooseSource(id)}>{sourceName[id]}</button>)}</div>
    <div className="civitai-toolbar">
      <div className="segmented">{([['image','Images'],['video','Video']] as const).map(([id,label])=><button key={id} aria-selected={area===id} role="tab" onClick={()=>{setArea(id);setArch('all');}}>{label}</button>)}</div>
      <div className="segmented">{([['LORA','LoRAs'],['Checkpoint','Models']] as const).map(([id,label])=><button key={id} aria-selected={kind===id} role="tab" onClick={()=>setKind(id)}>{label}</button>)}</div>
      <select aria-label="Model architecture" title="Model architecture" value={arch} onChange={e=>setArch(e.target.value)}>{(area==='image'?[['all','All architectures'],['qwen-image-2.1','Qwen-Image 2.1'],['krea-2','Krea 2'],['z-image','Z-Image'],['flux3-klein','FLUX.3 Klein'],['moss-image','MOSS Image']]:[['all','All architectures'],['minimax-h3','MiniMax H3'],['ltx25','LTX 2.5']]).map(([id,label])=><option key={id} value={id}>{label}</option>)}</select>
      <label className="gallery-search civitai-search"><input aria-label={`Search ${sourceName[source]} or paste a link`} value={query} onChange={e=>setQuery(e.target.value)} placeholder={`Search, or paste a ${sourceName[source]} link`}/>{query?<button className="icon-button" aria-label="Clear" onClick={()=>setQuery('')}><span className="glyph" aria-hidden="true">×</span></button>:null}</label>
      {kind==='Checkpoint'?<div className="segmented">{([['all','All'],['standard',arch==='krea-2'?'Raw':(arch==='z-image'||arch==='flux3-klein')?'Base':arch==='moss-image'?'SFT / Base':arch==='qwen-image-2.1'||area==='video'?'Standard':'Standard / Raw / Base'],['turbo',arch==='flux3-klein'?'Distilled':'Turbo']] as const).map(([id,label])=><button key={id} aria-selected={variant===id} role="tab" onClick={()=>setVariant(id)}>{label}</button>)}</div>:null}
      {indexing!==null?<span className="civitai-total" role="status"><span className="spinner-ring" aria-hidden="true"/> Finding more models…</span>:total!==null?<span className="civitai-total">{total} found</span>:null}
      <select aria-label="Sort" value={sort} onChange={e=>setSort(e.target.value)}><option value="Most Downloaded">Downloads</option><option value="Highest Rated">Top rated</option><option>Newest</option></select>
    </div>
    {error?<div className="message error" role="alert"><span>{error}</span><button className="icon-button" onClick={()=>setError('')} aria-label="Close"><span className="glyph" aria-hidden="true">×</span></button></div>:null}
    <div className="civitai-grid">{cards.map(card=><button key={card.id} className="civitai-card" onClick={()=>show(card.id)} disabled={opening===card.id}>
      <div className="civitai-thumb">{card.preview?<Media item={card.preview}/>:null}{card.installed?<span className="civitai-badge"><span aria-hidden="true">✓</span>Added</span>:null}{opening===card.id?<span className="civitai-opening"><span className="spinner-ring" aria-hidden="true"/></span>:null}</div>
      <strong>{card.name}</strong>{card.problem?<small className="civitai-file-problem">{card.problem}</small>:card.note?<small className="civitai-in-app">{card.note}</small>:null}<span className="civitai-variants">{[...new Set(card.versions.map(v=>kind==='Checkpoint'&&area==='image'?typeLabel(v.base_model,v.variant):baseName(v.base_model)))].map(v=><em key={v} className={v.endsWith('Turbo')?'turbo':'standard'}>{v}</em>)}</span><small><span className="civitai-creator">{card.creator}</span><span className="civitai-count" title="Downloads"><span aria-hidden="true">↓</span>{count(card.downloads)}</span><span className="civitai-count" title="Likes"><span aria-hidden="true">♥</span>{count(card.likes)}</span></small>
    </button>)}</div>
    {!cards.length&&!loading?<p className="civitai-empty">No {area==='image'?'Qwen-Image-2.1, Krea 2, Z-Image, FLUX.3 Klein or MOSS Image':'MiniMax H3 or LTX 2.5'} {kind==='LORA'?'LoRAs':'models'} found.</p>:null}
    {loading?<div className="civitai-empty"><span className="spinner-ring" aria-hidden="true"/></div>:cursor?<button className="button secondary civitai-more" onClick={()=>load(false)}>Load more</button>:null}
    {open?<CivitaiDetails key={`${openSource}:${open.id}`} source={openSource} api={api} model={open} models={models} prefer={arch} area={area} onClose={closeDetails} onAdded={()=>{setCards(old=>old.map(c=>c.id===open.id?{...c,installed:true}:c));}} onUse={item=>{closeDetails();onUse(item);}}/>:null}
  </main>;
}

function CivitaiDetails({source,api,model,models,prefer,area,onClose,onAdded,onUse}:{source:Source;api:Api;model:Details;models:ModelState|null;prefer:string;area:'image'|'video';onClose:()=>void;onAdded:()=>void;onUse:(item:InstalledItem)=>void}){
  const dialog=useRef<HTMLDialogElement>(null);
  const supported=model.versions.filter(v=>v.supported);
  // The dialog opens on the first version of the area being browsed (an image search never opens on a video LoRA),
  // and with an architecture filter on, on the first version of that architecture.
  const wanted:Record<string,string>={'qwen-image-2.1':'Qwen-Image-2.1','krea-2':'Krea 2','z-image':'Z-Image','minimax-h3':'MiniMax H3','ltx25':'LTX 2.5','flux3-klein':'FLUX.3 Klein','moss-image':'MOSS Image'};const opening=supported.find(v=>baseName(v.base_model)===wanted[prefer])??supported.find(v=>v.area===area)??supported[0];
  const [versionId,setVersionId]=useState(opening?.id??model.versions[0]?.id);
  const versionList=useRef<HTMLDivElement>(null);
  useEffect(()=>{const frame=requestAnimationFrame(()=>{const list=versionList.current;const chosen=list?.querySelector<HTMLElement>('[aria-checked="true"]');if(list&&chosen)list.scrollTop+=chosen.getBoundingClientRect().top-list.getBoundingClientRect().top-6;});return ()=>cancelAnimationFrame(frame);},[]);
  const version=model.versions.find(v=>v.id===versionId)!;
  const [fileId,setFileId]=useState<number|null>(version?.default_file??null);
  const [typeChoice,setTypeChoice]=useState<boolean|null>(null);
  const [image,setImage]=useState({versionId,index:0});const [error,setError]=useState('');
  const [requests,setRequests]=useState<string[]>([]);
  const [accepted,setAccepted]=useState<Record<string,CivitaiDownload>>({});
  const completed=useRef(new Set<string>());
  const lora=model.type==='LORA';
  const files=version?.files.filter(f=>lora?f.type==='Model':['Model','Diffusion Model','UNet'].includes(f.type))||[];
  const selectedFile=files.find(f=>f.id===fileId);
  // A repo can hold files for two architectures (BFS: Qwen-Image-2.1 and Krea 2): the selected file's own base decides.
  const entryId=`civitai-${lora?'lora':'model'}-${versionId}-file-${fileId}`;const video=version?.area==='video';const arch=archOf(selectedFile?.base_model??version?.base_model);const krea=arch==='krea';
  const builtIn=selectedFile?.in_app;
  const fileSupported=selectedFile?.supported??version?.supported;
  const needsType=!!version&&version.area==='image'&&fileSupported&&!(selectedFile?.turbo_known??version.turbo_known)&&!lora;
  const turbo=needsType?!!typeChoice:!!(selectedFile?.turbo_hint??version?.turbo_hint);
  const advice=selectedFile&&'author_settings' in selectedFile?selectedFile.author_settings:version?.author_settings;
  const hub=source!=='civitai';const fileName=(id:number|null)=>files.find(f=>f.id===id)?.name;
  // Civitai files are known by version and file id; Hugging Face and ModelScope files by repo and path (or the same file already added from elsewhere).
  const isFile=(m:ModelState['models'][number],id:number|null)=>hub?(hubOf(m)?.source===source&&hubOf(m)?.repo===model.id&&hubOf(m)?.path===fileName(id))||m.id===files.find(f=>f.id===id)?.installed_as:m.civitai?.version_id===versionId&&m.civitai?.file_id===id;
  const installedEntry=models?.models.find(m=>isFile(m,fileId)&&m.installed);const installed=!!installedEntry;
  const downloadId=(id:number|null)=>hub?`${source}:${model.id}:${fileName(id)}`:`civitai:${versionId}:${id}`;
  function fileTransfer(id:number|null){const key=downloadId(id);const local=accepted[key];const remote=models?.downloads?.find(d=>d.requested_id===key||!hub&&d.version_id===versionId&&d.file_id===id);return remote&&(!local||(remote.started_at??0)>=(local.started_at??0))?remote:local;}
  const transfer=fileTransfer(fileId);const mine=!!transfer;
  const running=requests.includes(downloadId(fileId))||transfer?.status==='running';
  useLayoutEffect(()=>{const node=dialog.current;const previous=document.activeElement as HTMLElement|null;const overflow=document.body.style.overflow;document.body.style.overflow='hidden';node?.showModal();node?.focus({preventScroll:true});return()=>{node?.close();document.body.style.overflow=overflow;previous?.focus({preventScroll:true});};},[]);
  function selectVersion(next:Version){setVersionId(next.id);setFileId(next.default_file??null);setImage({versionId:next.id,index:0});setTypeChoice(null);setError('');}
  useEffect(()=>{for(const d of models?.downloads??[]){const key=`${d.requested_id}:${d.started_at}`;const mine=hub?d.requested_id.startsWith(`${source}:${model.id}:`):model.versions.some(v=>v.id===(d.version_id??Number(d.requested_id.split(':')[1])));if(d.status==='succeeded'&&mine&&!completed.current.has(key)){completed.current.add(key);onAdded();}}},[models?.downloads]);
  async function add(){const key=downloadId(fileId);setError('');setRequests(old=>[...old,key]);try{const result=await api(hub?`/api/hub/${source}/install`:'/api/civitai/install',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(hub?{repo:model.id,path:fileName(fileId),turbo,title:model.name}:{version_id:versionId,file_id:fileId,turbo,title:model.versions.length>1?`${model.name} · ${version?.name}`:model.name})});if(result.download)setAccepted(old=>({...old,[key]:result.download}));}catch(e){setError((e as Error).message);}finally{setRequests(old=>old.filter(id=>id!==key));}}
  const sampling=selectedFile?.generation_defaults||version?.generation_defaults;
  const ltxVariant=sampling?.variant??version?.ltx_variant;
  const progress=mine&&transfer?.total_bytes?Math.round(100*(transfer.completed_bytes||0)/transfer.total_bytes):0;
  const samples=useRef<{t:number;b:number}[]>([]);
  const done=mine?transfer?.completed_bytes||0:0;
  useEffect(()=>{samples.current=[];},[versionId,fileId]);
  useEffect(()=>{if(!running){samples.current=[];return;}samples.current=[...samples.current.filter(x=>Date.now()-x.t<8000),{t:Date.now(),b:done}];},[done,running,versionId,fileId]);
  const span=samples.current.length>1?samples.current[samples.current.length-1]:null;const first=samples.current[0];
  const speed=span&&first&&span.t>first.t?(span.b-first.b)/((span.t-first.t)/1000):0;
  const left=speed>0&&transfer?.total_bytes?Math.round((transfer.total_bytes-done)/speed):0;
  const selectedImage=Math.min(image.versionId===versionId?image.index:0,Math.max(0,(version?.images.length||0)-1));
  return <dialog ref={dialog} className="civitai-details" aria-label={model.name} tabIndex={-1} onCancel={e=>{e.preventDefault();onClose();}} onClick={e=>{if(e.target!==dialog.current)return;const r=dialog.current.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)onClose();}}>
    <header className="civitai-details-heading"><div><h2>{model.name}</h2><p>{lora?'LoRA':'Model'} by {model.creator} · <a href={model.url} target="_blank" rel="noreferrer">Open on {sourceName[source]}</a></p></div><button className="icon-button" onClick={onClose} aria-label="Close"><span className="glyph" aria-hidden="true">×</span></button></header>
    <div className="civitai-details-body">
    <div className="civitai-media"><div className="civitai-preview"><Media key={`${versionId}:${selectedImage}`} item={version?.images[selectedImage]} className="civitai-hero" active/></div>{(version?.images.length||0)>1?<div className="civitai-strip" aria-label="Preview images">{version.images.map((item,i)=><button key={`${versionId}:${i}`} aria-label={`Preview ${i+1}`} aria-pressed={i===selectedImage} onClick={()=>setImage({versionId,index:i})}><Media item={item}/></button>)}</div>:null}</div>
    <section className="civitai-info">
      <div className="field"><span className="field-label">Versions on this page · {model.versions.length}</span><div className="civitai-versions" role="radiogroup" aria-label="Version" ref={versionList}>
        {model.versions.map(v=>{const choices=v.files.filter(f=>['Model','Diffusion Model','UNet'].includes(f.type));const added=models?.models.filter(m=>(hub?hubOf(m)?.source===source&&hubOf(m)?.repo===model.id:m.civitai?.version_id===v.id)&&m.installed).length||0;
          return <button key={v.id} type="button" role="radio" aria-checked={v.id===versionId} className="civitai-version" onClick={()=>selectVersion(v)}>
            <b>{v.name}</b><span>{baseName(v.base_model)}{lora?' LoRA':''} · {choices.length} {choices.length===1?'file':'files'}</span>
            <small>{[...new Set(choices.map(f=>(f.precision||f.format||'Unknown precision').toUpperCase()))].join(' · ')}</small>
            {added?<em><span aria-hidden="true">✓</span>{added} installed</em>:null}
          </button>;})}</div></div>
      {!version?.supported?<div className="message warning"><span>{version?.problem||`This version is for ${version?.base_model}, which this app cannot run yet.`}</span></div>:null}
      {files.length?<div className="field civitai-file-field"><span className="field-label">File</span><div className="civitai-files" role="radiogroup" aria-label="File">{files.map(f=>{const d=fileTransfer(f.id);const added=models?.models.some(m=>isFile(m,f.id)&&m.installed);const busy=d?.status==='running'||requests.includes(downloadId(f.id));const pct=d?.total_bytes?Math.round(100*(d.completed_bytes||0)/d.total_bytes):0;const selected=f.id===fileId;const label=(f.precision||f.format||'Unknown precision').toUpperCase();return <button key={f.id} type="button" role="radio" aria-checked={selected} aria-label={`${label} · ${gb(f.bytes)} · ${f.name}`} className="civitai-file" title={f.name} onClick={()=>{setFileId(f.id);setTypeChoice(null);setError('');}}>
        <span className="civitai-file-check">{selected?<span className="glyph" aria-hidden="true">✓</span>:null}</span><span className="civitai-file-copy"><span className="civitai-file-top"><b>{label}</b><span>{f.format}</span><strong>{gb(f.bytes)}</strong></span><small>{f.base_model&&f.base_model!==version.base_model?baseName(f.base_model)+(f.family?' · ':''):''}{f.family?(f.family==='minimax-h3-ref2va'?'Character reference':f.family==='minimax-h3'?'Text and first frame':f.turbo_known?typeLabel(version.base_model,f.turbo_hint?'turbo':'standard'):''):''}{f.generation_defaults?` · ${f.generation_defaults.steps} steps`:''}</small><span className="civitai-file-name">{f.name}</span>{f.supported===false?<small className="civitai-file-problem">{f.problem||'Unsupported file'}</small>:f.in_app?<small className="civitai-in-app">Built into the app: {f.in_app.where}</small>:null}{busy?<span className="civitai-file-state"><span className="spinner-ring" aria-hidden="true"/>{d?.stage==='verifying'?'Checking file':`Downloading ${pct}%`}</span>:added?<span className="civitai-file-state"><span aria-hidden="true">✓</span>Installed</span>:d?.status==='failed'?<span className="civitai-file-problem">Download failed</span>:null}</span>
        {busy&&d?.total_bytes?<progress aria-label={`${label} download`} value={d.completed_bytes||0} max={d.total_bytes}/>:null}
      </button>;})}</div><small className="muted">Size on disk. GPU memory use also depends on the model and output size.</small></div>:null}
      <div className="civitai-usage">{lora?<>
        <div><b>Works with</b><span>{video?(version?.base_model?.startsWith('LTX')?'LTX 2.5 video models (Text to video, Image to video, Character reference)':'MiniMax H3 video models (Text to video, Image to video, Video to video, Character reference)'):arch==='flux3'?'FLUX.3 Klein models (Base and Distilled)':arch==='moss'?'MOSS Image models (SFT, Base and Turbo)':krea?'Krea 2 models (Raw and Turbo)':arch==='zimage'?'Z-Image models (Base and Turbo)':'All Qwen-Image-2.1 models (Standard and Turbo)'}</span></div>
        <div><b>Trigger words</b><span>{version?.trained_words.length?version.trained_words.join(', '):'None. Describe the effect in your prompt.'}</span></div>
        <div><b>Strength</b><span>{version?.suggested_strength?`${version.suggested_strength} (from the description)`:'1.0 (no value in the description)'}</span></div>
      </>:video?<><div><b>Loads as</b><span>{ltxVariant==='dev'?`LTX 2.5 dev with the official distilled LoRA at strength ${sampling?.distill_lora_strength??0.5}`:ltxVariant==='distilled'?'LTX 2.5 distilled. Uses its built-in eight-step model.':selectedFile?.family==='minimax-h3-ref2va'?'MiniMax H3 Ref2VA: reference images, video and audio'+(selectedFile.modes?.includes('text')?', or text only':''):'MiniMax H3 FL2VA: text, first frame and last frame'}</span></div><div><b>Generation settings</b><span>{videoSettingsText(sampling,ltxVariant)}</span></div></>:<><div><b>Loads as</b><span>{`${archName[arch]} ${turbo?(arch==='flux3'?'Distilled':'Turbo'):standardWord[arch]}: ${settingsText(advice,arch,turbo)}`}</span></div><div><b>VAE</b><span>{arch==='flux3'?'FLUX.3 image decoder (FLUX.2 VAE)':krea?'Krea 2 VAE (Qwen-Image VAE)':arch==='zimage'?'Z-Image VAE (Flux ae)':version?.vae_hint==='vae-texture-fix'?'Texture fix (named by the page)':version?.vae_hint==='vae'?'Standard Qwen-Image-2.1 VAE (shipped with the model)':version?.vae_hint==='file'?'The VAE file that ships with this version (downloaded too)':'Auto: Texture fix'}</span></div></>}</div>
      {needsType?<div className="civitai-type-choice"><p>The page does not say whether this is a Turbo or a {standardWord[arch]} model. Choose one. Turbo: 8 steps, CFG 1. {krea?'Raw: 52 steps, CFG 4.5':arch==='zimage'?'Base: 30 steps, CFG 4':arch==='moss'?'SFT or Base: 50 steps, CFG 3':'Standard: 40 steps, CFG 2 with a negative prompt'}. The example images on Civitai often show it.</p><div className="segmented" role="radiogroup" aria-label="Model type"><button type="button" role="radio" aria-checked={typeChoice===true} aria-selected={typeChoice===true} onClick={()=>setTypeChoice(true)}>Turbo</button><button type="button" role="radio" aria-checked={typeChoice===false} aria-selected={typeChoice===false} onClick={()=>setTypeChoice(false)}>{standardWord[arch]}</button></div></div>:null}
      {version?.description||model.description?<details className="disclosure"><summary>Description</summary><p className="civitai-description">{version?.description||model.description}</p></details>:null}
    </section>
    </div>
    <div className="civitai-details-footer">
      {error||transfer?.status==='failed'?<div className="message error" role="alert"><span>{error||transfer?.message}</span></div>:null}
      <div className="civitai-actions">{installed?<button className="button primary" onClick={()=>onUse({id:installedEntry?.id||entryId,kind:video?(lora?'video-lora':'video'):(lora?'image-lora':'image')})}><span aria-hidden="true">✓</span>{lora?'Use this LoRA':'Use this model'}</button>
        :builtIn?<button className="button primary" disabled>Already in the app</button>
        :<button className="button primary" disabled={!fileSupported||fileId===null||running||(needsType&&typeChoice===null)} onClick={add}>{running?<><span className="spinner-ring" aria-hidden="true"/>{transfer?.stage==='verifying'?'Checking file…':`Adding… ${progress}%`}</>:<>Add to Qwen{files.find(f=>f.id===fileId)?` · ${gb(files.find(f=>f.id===fileId)!.bytes)}`:''}</>}</button>}
        {running?<button className="text-button" onClick={()=>(hub?api('/api/hub/cancel',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({download_id:downloadId(fileId)})}):api(`/api/civitai/install/${versionId}/cancel?file_id=${fileId}`,{method:'POST'})).catch(e=>setError(e.message))}>Cancel</button>:null}</div>
      {running&&mine&&transfer?.total_bytes?<div className="civitai-progress"><b>{selectedFile?.precision?.toUpperCase()||selectedFile?.format} · {selectedFile?.name}</b><progress value={done} max={transfer.total_bytes}/><span>{gb(done)} of {gb(transfer.total_bytes)}{speed>0?` · ${(speed/1e6).toFixed(0)} MB/s · ${left>=60?`${Math.floor(left/60)}m ${String(left%60).padStart(2,'0')}s`:`${left}s`} left`:''}</span></div>:null}
      {!installed&&models?.models.some(m=>m.installed&&(hub?hubOf(m)?.source===source&&hubOf(m)?.repo===model.id:m.civitai?.version_id===versionId))?<small>A different file of this {hub?'repo':'version'} is installed. This file is added separately.</small>:null}
      {builtIn&&!installed?<small className="civitai-in-app">This exact file is built into the app: {builtIn.where}. {models?.models.find(m=>m.id===builtIn.id)?.installed?'It is already downloaded.':'It downloads when you first use it.'}</small>:null}
      {hub&&model.gated?<small>This repo is gated: accept its terms on Hugging Face and add a token before adding it.</small>:null}
    </div>
  </dialog>;
}
