/** React wrappers of the connect flows (weboss hooks/useOAuthFlow.ts) and the connection status (weboss App.tsx status
 * sync: every 60 s and when the tab becomes visible). */
import {useCallback,useEffect,useRef,useState} from 'react';
import type {Api} from '../ModelSettings';
import type {LlmModel,LlmSettings,OAuthProvider,OAuthStatus} from './llmTypes';
import * as auth from './authService';
import {AntigravityFlow,OAuthFlow,browserTimers,oauthUsable,selectionConnected,selectionLabel} from './oauthMachine';

const open=(url:string,name:string,features:string)=>{window.open(url,name,features);};

/** The PKCE and device flow. `changed` runs after a connect or a disconnect, so the caller reloads the status. */
export function useOAuthFlow(api:Api,changed:()=>void){
  const changedRef=useRef(changed);
  changedRef.current=changed;
  const [flow]=useState(()=>new OAuthFlow({
    start:provider=>auth.oauthStart(api,provider),
    poll:(state,provider)=>auth.oauthPoll(api,state,provider),
    exchange:(provider,input)=>auth.oauthExchange(api,provider,input),
    disconnect:provider=>auth.oauthDisconnect(api,provider),
    confirm:async provider=>oauthUsable((await auth.getOAuthStatus(api))[provider]),
    connected:async(provider:OAuthProvider)=>{await auth.setAuthMode(api,provider,'oauth');changedRef.current();},
    disconnected:async(provider:OAuthProvider)=>{await auth.setAuthMode(api,provider,'apiKey');changedRef.current();},
    open,timers:browserTimers,
  }));
  const [state,setState]=useState(flow.state);
  useEffect(()=>{const stop=flow.subscribe(setState);return()=>{stop();flow.stopPolling();};},[flow]);
  return {
    ...state,
    setCallbackInput:(value:string)=>flow.setCallbackInput(value),
    startOAuth:(provider:OAuthProvider)=>flow.start(provider),
    finishManual:(provider:OAuthProvider,input:string)=>flow.finishManual(provider,input),
    disconnect:(provider:OAuthProvider)=>flow.disconnect(provider),
    resetOAuth:()=>flow.reset(),
  };
}

export function useAntigravityFlow(api:Api,changed:()=>void){
  const changedRef=useRef(changed);
  changedRef.current=changed;
  const [flow]=useState(()=>new AntigravityFlow({
    start:()=>auth.startAntigravityOAuth(api),
    poll:state=>auth.pollAntigravityOAuth(api,state),
    exchange:input=>auth.exchangeAntigravityOAuth(api,input),
    disconnect:()=>auth.disconnectAntigravityOAuth(api),
    connected:()=>changedRef.current(),
    disconnected:()=>changedRef.current(),
    open,timers:browserTimers,
  }));
  const [state,setState]=useState(flow.state);
  useEffect(()=>{const stop=flow.subscribe(setState);return()=>{stop();flow.dispose();};},[flow]);
  return {...state,setPaste:(value:string)=>flow.setPaste(value),connect:()=>flow.connect(),submit:()=>flow.submit(),disconnect:()=>flow.disconnect()};
}

export const STATUS_EVERY_MS=60_000;

/** The connections and the saved selection, read every 60 s and when the tab becomes visible. `connected` is true when
 * the saved selection can answer; `label` is "<connection> | <model>" then, else "Connect a model". */
export function useLlmStatus(api:Api){
  const [status,setStatus]=useState<OAuthStatus>({});
  const [settings,setSettings]=useState<LlmSettings|null>(null);
  const [models,setModels]=useState<LlmModel[]>([]);
  const refresh=useCallback(()=>{
    auth.getOAuthStatus(api).then(setStatus,()=>{});
    auth.getLlmSettings(api).then(setSettings,()=>{});
  },[api]);
  useEffect(()=>{
    refresh();
    const timer=window.setInterval(refresh,STATUS_EVERY_MS);
    const visible=()=>{if(document.visibilityState==='visible')refresh();};
    document.addEventListener('visibilitychange',visible);
    return()=>{window.clearInterval(timer);document.removeEventListener('visibilitychange',visible);};
  },[refresh]);
  const provider=settings?.provider,mode=settings?settings.authModes[settings.provider]:undefined;
  useEffect(()=>{
    if(!provider||!mode)return;
    let active=true;
    auth.getLlmModels(api,provider,mode).then(rows=>{if(active)setModels(rows);},()=>{});
    return()=>{active=false;};
  },[api,provider,mode]);
  const connected=selectionConnected(settings,status);
  const name=models.find(m=>m.id===settings?.model)?.name||settings?.model||'';
  return {connected,label:connected&&settings?selectionLabel(settings.authModes[settings.provider],name):'Connect a model',refresh,status,settings};
}
