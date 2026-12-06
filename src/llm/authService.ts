/** The /api/oauth/* and /api/llm/* calls (weboss services/authService.ts and antigravityImageAuthService.ts), through the
 * app's api helper (session token, the Moise relay, offline handling). The helper throws the server's error text. */
import type {Api} from '../ModelSettings';
import type {
  AntigravityExchangeResponse,AntigravityStatus,AuthMode,LlmModel,LlmProvider,LlmSettings,LlmTestBody,LlmTestResponse,
  OAuthPollResponse,OAuthProvider,OAuthStartResponse,OAuthStatus,XaiDevicePollResponse,XaiDeviceStartResponse,
} from './llmTypes';

const json=(method:string,body:unknown):RequestInit=>({method,headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});

export const getOAuthStatus=(api:Api):Promise<OAuthStatus>=>api('/api/oauth/status');

export function oauthStart(api:Api,provider:OAuthProvider):Promise<OAuthStartResponse|XaiDeviceStartResponse>{
  return provider==='xai'?api('/api/oauth/xai/device/start',json('POST',{})):api('/api/oauth/start',json('POST',{provider}));
}
export async function oauthPoll(api:Api,state:string,provider?:OAuthProvider):Promise<OAuthPollResponse|XaiDevicePollResponse>{
  const path=provider==='xai'?`/api/oauth/xai/device/poll/${encodeURIComponent(state)}`:`/api/oauth/poll/${encodeURIComponent(state)}`;
  return api(path);
}
export const oauthExchange=(api:Api,provider:OAuthProvider,callbackInput:string)=>api('/api/oauth/exchange',json('POST',{provider,callbackInput}));
export function oauthDisconnect(api:Api,provider:OAuthProvider){
  return provider==='xai'?api('/api/oauth/xai/disconnect',json('POST',{})):api('/api/oauth/disconnect',json('POST',{provider}));
}
export function oauthRefresh(api:Api,provider:OAuthProvider){
  return provider==='xai'?api('/api/oauth/xai/refresh',json('POST',{})):api('/api/oauth/refresh',json('POST',{provider}));
}

export const getAntigravityStatus=(api:Api):Promise<AntigravityStatus>=>api('/api/oauth/antigravity/status');
export const startAntigravityOAuth=(api:Api):Promise<OAuthStartResponse>=>api('/api/oauth/antigravity/start',{method:'POST'});
export const pollAntigravityOAuth=(api:Api,state:string):Promise<OAuthPollResponse>=>api(`/api/oauth/antigravity/poll/${encodeURIComponent(state)}`);
export const exchangeAntigravityOAuth=(api:Api,callbackInput:string):Promise<AntigravityExchangeResponse>=>
  api('/api/oauth/antigravity/exchange',json('POST',{callbackInput}));
export const refreshAntigravityOAuth=(api:Api)=>api('/api/oauth/antigravity/refresh',{method:'POST'});
export const disconnectAntigravityOAuth=(api:Api)=>api('/api/oauth/antigravity/disconnect',{method:'POST'});

export const getLlmSettings=(api:Api):Promise<LlmSettings>=>api('/api/llm/settings');
export const saveLlmSettings=(api:Api,settings:Omit<LlmSettings,'keys'>):Promise<LlmSettings>=>api('/api/llm/settings',json('PUT',settings));
/** An empty key deletes the saved one. */
export const saveLlmKey=(api:Api,provider:LlmProvider,key:string):Promise<LlmSettings>=>api('/api/llm/keys',json('PUT',{provider,key}));
export const getLlmModels=(api:Api,provider:LlmProvider,authMode:AuthMode):Promise<LlmModel[]>=>
  api(`/api/llm/models?provider=${encodeURIComponent(provider)}&authMode=${encodeURIComponent(authMode)}`);
export const testLlm=(api:Api,body:LlmTestBody={}):Promise<LlmTestResponse>=>api('/api/llm/test',json('POST',body));

/** weboss sets authModes[provider] on a connect (oauth) and a disconnect (apiKey); Qwen keeps the settings on the server. */
export async function setAuthMode(api:Api,provider:LlmProvider,mode:AuthMode):Promise<LlmSettings>{
  const {keys:_keys,...settings}=await getLlmSettings(api);
  return saveLlmSettings(api,{...settings,authModes:{...settings.authModes,[provider]:mode}});
}

export type LlmSelection={provider:LlmProvider;authMode:AuthMode;model:string;reasoning:string};
/** Saves a picker choice as the selection the Director's plan, write and check steps use. */
export async function saveSelection(api:Api,selection:LlmSelection):Promise<LlmSettings>{
  const {keys:_keys,...settings}=await getLlmSettings(api);
  return saveLlmSettings(api,{...settings,provider:selection.provider,model:selection.model,reasoning:selection.reasoning,
    authModes:{...settings.authModes,[selection.provider]:selection.authMode}});
}
