/** The model picker (weboss FloatingModelDock LLM card): engine tabs with a connected dot, the connection chips of the
 * engine, the models of that connection and the reasoning level. The caller saves the choice (saveSelection). */
import {useEffect,useState} from 'react';
import type {Api} from '../ModelSettings';
import type {AuthMode,LlmModel,LlmProvider} from './llmTypes';
import {getLlmModels,type LlmSelection} from './authService';
import {LLM_PROVIDERS,PROVIDER_LABEL,authModesOf,chipLabel,modeConnected,pickModel,providerConnected,reasoningLabel} from './oauthMachine';
import {useLlmStatus} from './useOAuthFlow';
import './llm.css';

export function LlmPicker({api,value,onChange}:{api:Api;value:LlmSelection|null;onChange(next:LlmSelection):void}){
  const {status,settings}=useLlmStatus(api);
  const keys=settings?.keys||{};
  const current:LlmSelection|null=value||(settings?{provider:settings.provider,authMode:settings.authModes[settings.provider],model:settings.model,reasoning:settings.reasoning}:null);
  const [models,setModels]=useState<LlmModel[]>([]);
  const [error,setError]=useState('');
  const provider=current?.provider,mode=current?.authMode;
  useEffect(()=>{
    if(!provider||!mode)return;
    let active=true;
    getLlmModels(api,provider,mode).then(rows=>{if(active)setModels(rows);},e=>{if(active)setError((e as Error).message);});
    return()=>{active=false;};
  },[api,provider,mode]);
  if(!current)return null;

  async function choose(next:LlmProvider,nextMode:AuthMode){
    setError('');
    try{
      const rows=await getLlmModels(api,next,nextMode);
      const model=pickModel(next,nextMode,rows,settings?.lastTextModels||{});
      onChange({provider:next,authMode:nextMode,model,reasoning:rows.find(m=>m.id===model)?.defaultReasoning||'off'});
    }catch(e){setError((e as Error).message);}
  }
  function chooseModel(id:string){
    const row=models.find(m=>m.id===id);
    const reasoning=row&&row.reasoningLevels.includes(current!.reasoning)?current!.reasoning:row?.defaultReasoning||'off';
    onChange({...current!,model:id,reasoning});
  }
  const connected=modeConnected(current.provider,current.authMode,status,keys);
  const levels=models.find(m=>m.id===current.model)?.reasoningLevels||[];
  return <div className="llm-picker">
    <div className="llm-tabs" role="group" aria-label="Engine">{LLM_PROVIDERS.map(p=>
      <button type="button" key={p} aria-pressed={p===current.provider} onClick={()=>{if(p!==current.provider)void choose(p,settings?.authModes[p]||authModesOf(p)[0]);}}>
        <span className={`llm-dot${providerConnected(p,p===current.provider?current.authMode:settings?.authModes[p]||'oauth',status,keys)?' on':''}`} aria-hidden="true"/>{PROVIDER_LABEL[p]}
      </button>)}</div>
    <div className="llm-chips" role="group" aria-label="Connection">{authModesOf(current.provider).map(m=>
      <button type="button" key={m} aria-pressed={m===current.authMode} onClick={()=>{if(m!==current.authMode)void choose(current.provider,m);}}>{chipLabel(current.provider,m)}</button>)}
      <span className={connected?'llm-via on':'llm-via'}>{connected?`via ${chipLabel(current.provider,current.authMode)}`:'not connected'}</span>
    </div>
    <div className="llm-selects">
      <label>Model<select className={connected?'':'dim'} value={current.model} onChange={e=>chooseModel(e.target.value)}>
        {models.some(m=>m.id===current.model)?null:<option value={current.model}>{current.model}</option>}
        {models.map(m=><option key={m.id} value={m.id}>{m.name}</option>)}
      </select></label>
      {levels.length>1?<label>Reasoning<select value={current.reasoning} onChange={e=>onChange({...current,reasoning:e.target.value})}>
        {levels.map(level=><option key={level} value={level}>{reasoningLabel(current.model,level)}</option>)}
      </select></label>:null}
    </div>
    {error?<p className="llm-error-text" role="alert">{error}</p>:null}
  </div>;
}
