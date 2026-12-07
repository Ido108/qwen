/** The pure logic of the model connections (weboss hooks/useOAuthFlow.ts and the ModelConnectModal helpers), with no
 * React and no fetch, so node tests drive it with fake timers. useOAuthFlow.ts and ModelConnectModal.tsx wrap it. */
import type {AuthMode,ConnectProvider,LlmModel,LlmProvider,LlmSettings,OAuthProvider,OAuthStatus,ProviderStatus,XaiDeviceStartResponse} from './llmTypes';

export type OAuthStep='idle'|'waiting'|'exchanging'|'success'|'error';
export type DeviceInfo={userCode:string;verificationUri:string;verificationUriComplete:string;expiresInMs:number;intervalMs:number};
export type OAuthFlowState={
  step:OAuthStep;url:string;deviceInfo:DeviceInfo|null;provider:OAuthProvider|null;callbackInput:string;errorMsg:string;disconnecting:boolean;
};
export type StartAnswer={authUrl:string;state:string}|XaiDeviceStartResponse;
export type PollAnswer={status:string;success?:boolean;error?:string};
export type Timers={
  setInterval(run:()=>void,ms:number):unknown;clearInterval(id:unknown):void;setTimeout(run:()=>void,ms:number):unknown;
};
export const browserTimers:Timers={
  setInterval:(run,ms)=>window.setInterval(run,ms),clearInterval:id=>window.clearInterval(id as number),
  setTimeout:(run,ms)=>window.setTimeout(run,ms),
};

export const POLL_MS=2000;
export const TIMEOUT_MS=5*60*1000;
export const SUCCESS_MS=3000;
export const TIMEOUT_TEXT='OAuth timed out after 5 minutes. Please try again.';
export const POPUP_FEATURES='width=600,height=700';

const isDevice=(started:StartAnswer):started is XaiDeviceStartResponse=>'userCode' in started;
/** The device flow polls at its own interval (never under 1.5 s), the others every 2 s. */
export function pollEveryMs(started:StartAnswer):number{return isDevice(started)?Math.max(1500,started.intervalMs||5000):POLL_MS;}
/** The device flow waits for its code's life (never under a minute), the others 5 minutes. The text says 5 minutes either way, as weboss. */
export function timeoutMs(started:StartAnswer):number{return isDevice(started)?Math.max(60*1000,started.expiresInMs||TIMEOUT_MS):TIMEOUT_MS;}

export type FlowDeps={
  start(provider:OAuthProvider):Promise<StartAnswer>;
  poll(state:string,provider:OAuthProvider):Promise<PollAnswer>;
  exchange(provider:OAuthProvider,callbackInput:string):Promise<unknown>;
  disconnect(provider:OAuthProvider):Promise<unknown>;
  /** The server's word that the provider is connected now (/api/oauth/status; the export hides the tokens). */
  confirm(provider:OAuthProvider):Promise<boolean>;
  /** After a connect: the provider's connection becomes oauth. After a disconnect: apiKey. */
  connected(provider:OAuthProvider):Promise<unknown>|void;
  disconnected(provider:OAuthProvider):Promise<unknown>|void;
  open(url:string,name:string,features:string):void;
  timers:Timers;
};

const message=(error:unknown)=>error instanceof Error?error.message:String(error);
export const idleFlow:OAuthFlowState={step:'idle',url:'',deviceInfo:null,provider:null,callbackInput:'',errorMsg:'',disconnecting:false};

/** One connect flow of the PKCE providers and the xAI device code: start, popup, poll, timeout, paste, disconnect. */
export class OAuthFlow{
  state:OAuthFlowState=idleFlow;
  private listeners=new Set<(state:OAuthFlowState)=>void>();
  private pollTimer:unknown=null;
  private pollState='';
  constructor(private deps:FlowDeps){}
  subscribe(listener:(state:OAuthFlowState)=>void){this.listeners.add(listener);return()=>{this.listeners.delete(listener);};}
  private set(change:Partial<OAuthFlowState>){this.state={...this.state,...change};for(const listener of this.listeners)listener(this.state);}
  setCallbackInput(value:string){this.set({callbackInput:value});}
  stopPolling(){if(this.pollTimer!==null){this.deps.timers.clearInterval(this.pollTimer);this.pollTimer=null;}this.pollState='';}

  private async complete(provider:OAuthProvider){
    if(!await this.deps.confirm(provider))throw new Error(`${provider} connected on the server, but no ${provider} token was returned to the UI.`);
    await this.deps.connected(provider);
    this.set({step:'success',deviceInfo:null});
    this.stopPolling();
    this.deps.timers.setTimeout(()=>this.set({step:'idle'}),SUCCESS_MS);
  }

  async start(provider:OAuthProvider){
    try{
      this.set({errorMsg:'',callbackInput:'',deviceInfo:null});
      this.stopPolling();
      const started=await this.deps.start(provider);
      const state=started.state;
      const url=isDevice(started)?started.verificationUriComplete:started.authUrl;
      this.set({url,provider,step:'waiting'});
      if(isDevice(started))this.set({deviceInfo:{userCode:started.userCode,verificationUri:started.verificationUri,
        verificationUriComplete:started.verificationUriComplete,expiresInMs:started.expiresInMs,intervalMs:started.intervalMs}});
      if(url)this.deps.open(url,'_blank',POPUP_FEATURES);
      this.pollState=state;
      this.pollTimer=this.deps.timers.setInterval(async()=>{
        try{
          const result=await this.deps.poll(state,provider);
          if(result.status==='completed'||result.status==='connected'){
            if(result.success)await this.complete(provider);
            else{this.set({errorMsg:result.error||'Authentication failed',step:'error'});this.stopPolling();}
          }else if(result.status==='denied'||result.status==='expired'||result.status==='failed'){
            this.set({errorMsg:result.error||'Authentication failed',step:'error'});this.stopPolling();
          }
        }catch{/* a network error: keep polling until the timeout */}
      },pollEveryMs(started));
      this.deps.timers.setTimeout(()=>{
        if(this.pollState===state){this.stopPolling();this.set({step:'error',errorMsg:TIMEOUT_TEXT});}
      },timeoutMs(started));
    }catch(error){this.set({errorMsg:message(error),step:'error'});}
  }

  /** Submit: the pasted callback URL, code#state or sk-ant-oat token. */
  async finishManual(provider:OAuthProvider,input:string){
    try{
      this.set({errorMsg:''});
      if(!input.trim())return;
      this.set({step:'exchanging'});
      this.stopPolling();
      await this.deps.exchange(provider,input.trim());
      await this.complete(provider);
    }catch(error){this.set({errorMsg:message(error),step:'error'});}
  }

  async disconnect(provider:OAuthProvider){
    try{
      this.set({disconnecting:true});
      await this.deps.disconnect(provider);
      await this.deps.disconnected(provider);
      this.set({step:'idle',deviceInfo:null});
    }catch(error){this.set({errorMsg:message(error)});}
    finally{this.set({disconnecting:false});}
  }

  reset(){this.set({step:'idle',provider:null,errorMsg:'',callbackInput:'',deviceInfo:null});this.stopPolling();}
}

// ---------------------------------------------------------------- connection state (weboss isConnected, hasProviderOAuthToken)

export const CONNECT_PROVIDERS:ConnectProvider[]=['gemini','openai','xai','anthropic'];
export const LLM_PROVIDERS:LlmProvider[]=['gemini','openai','anthropic','xai','kimi'];
export type Brand={label:string;letter:string;capability:string;oauthProvider?:OAuthProvider;device?:boolean;tokenPaste?:boolean};
export const BRANDS:Record<ConnectProvider,Brand>={
  gemini:{label:'Gemini',letter:'G',capability:'LLM + Images',oauthProvider:'gemini'},
  openai:{label:'OpenAI',letter:'O',capability:'',oauthProvider:'openai'},
  xai:{label:'Grok',letter:'X',capability:'',oauthProvider:'xai',device:true},
  anthropic:{label:'Claude',letter:'C',capability:'',oauthProvider:'anthropic',tokenPaste:true},
};
export const PROVIDER_LABEL:Record<LlmProvider,string>={gemini:'Gemini',openai:'OpenAI',anthropic:'Claude',xai:'Grok',kimi:'Kimi'};
export const KEY_PLACEHOLDER:Record<LlmProvider,string>={gemini:'AIza...',openai:'sk-...',anthropic:'sk-ant-api...',xai:'xai-...',kimi:'sk-...'};

/** A provider's sign-in counts when the server says connected, usable and not waiting for a reconnect. */
export function oauthUsable(status:ProviderStatus|undefined):boolean{
  return !!status&&status.connected&&status.usable!==false&&!status.reconnectRequired;
}
/** A "Use your subscription" card shows Connected by a usable sign-in or an API key. */
export function isConnected(provider:ConnectProvider,status:OAuthStatus,keys:Partial<Record<LlmProvider,boolean>>):boolean{
  return oauthUsable(status[provider])||!!keys[provider];
}
/** One connection of one provider (weboss FloatingModelDock modeConnected). */
export function modeConnected(provider:LlmProvider,mode:AuthMode,status:OAuthStatus,keys:Partial<Record<LlmProvider,boolean>>):boolean{
  if(mode==='apiKey')return !!keys[provider];
  return provider!=='kimi'&&oauthUsable(status[provider]);
}
/** The engine tab's dot (weboss providerConnected): kimi needs a key; the others any of their connections. */
export function providerConnected(provider:LlmProvider,_mode:AuthMode,status:OAuthStatus,keys:Partial<Record<LlmProvider,boolean>>):boolean{
  if(provider==='kimi')return !!keys.kimi;
  return modeConnected(provider,'oauth',status,keys)||!!keys[provider];
}
/** The connections a provider offers, in the picker's order. */
export function authModesOf(provider:LlmProvider):AuthMode[]{
  if(provider==='kimi')return ['apiKey'];
  return ['oauth','apiKey'];
}
const OAUTH_CHIP:Record<LlmProvider,string>={gemini:'Google',openai:'Codex',xai:'xAI',anthropic:'Claude',kimi:'Kimi'};
export function chipLabel(provider:LlmProvider,mode:AuthMode):string{
  return mode==='apiKey'?'API Key':OAUTH_CHIP[provider];
}
const MODE_LABEL:Record<AuthMode,string>={oauth:'OAuth',apiKey:'API Key'};
/** The top-bar label of weboss LLMModelDropdown: "<connection> | <model name>". */
export function selectionLabel(mode:AuthMode,modelName:string):string{return `${MODE_LABEL[mode]} | ${modelName}`;}

/** The reasoning select shows "none" for "off" where "off" sends the real none effort (weboss getReasoningLevelLabel). */
export function reasoningLabel(modelId:string,level:string):string{
  if(modelId==='grok-4.3-latest'&&level==='off')return 'none';
  if(/^(?:gpt-5\.\d|gpt-6(?:\.1-terra|-(?:sol|luna)))/.test(modelId)&&level==='off')return 'none';
  return level;
}

/** The remembered model of provider:authMode, else gemini-3.8-flash for Gemini, else the first model of that connection. */
export function pickModel(provider:LlmProvider,mode:AuthMode,models:LlmModel[],lastTextModels:Record<string,string>):string{
  const remembered=lastTextModels[`${provider}:${mode}`]||lastTextModels[provider];
  if(remembered&&models.some(m=>m.id===remembered))return remembered;
  if(provider==='gemini'&&models.some(m=>m.id==='gemini-3.8-flash'))return 'gemini-3.8-flash';
  return models[0]?.id||'';
}

/** The saved selection is usable: its provider's chosen connection is connected. */
export function selectionConnected(settings:LlmSettings|null,status:OAuthStatus):boolean{
  if(!settings)return false;
  return modeConnected(settings.provider,settings.authModes[settings.provider]||'apiKey',status,settings.keys);
}

/** A key pasted twice is cut at the second copy of its prefix (weboss dedupApiKeyInput). */
export function dedupApiKeyInput(value:string):string{
  const v=String(value||'').trim();
  if(!v)return v;
  for(const prefix of ['sk-proj-','sk-svcacct-','sk-','AIzaSy','xai-','r8_']){
    if(!v.startsWith(prefix))continue;
    const second=v.indexOf(prefix,prefix.length);
    if(second>0)return v.slice(0,second);
  }
  return value;
}
