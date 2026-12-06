/** "All Connections" (weboss components/ModelConnectModal.tsx): the "Use your subscription" cards, the API keys and the
 * connect dialog with its four flow views. Plain text and typographic marks only, in the app's own light style. */
import {useEffect,useRef,useState,type ReactNode} from 'react';
import type {Api} from '../ModelSettings';
import type {ConnectProvider,LlmProvider,LlmSettings,OAuthStatus} from './llmTypes';
import {saveLlmKey} from './authService';
import {BRANDS,CONNECT_PROVIDERS,KEY_PLACEHOLDER,LLM_PROVIDERS,PROVIDER_LABEL,dedupApiKeyInput,isConnected,oauthUsable} from './oauthMachine';
import {useAntigravityFlow,useLlmStatus,useOAuthFlow} from './useOAuthFlow';
import './llm.css';

type Keys=Partial<Record<LlmProvider,boolean>>;
const NO_AUTOFILL={autoComplete:'off',autoCorrect:'off',autoCapitalize:'off',spellCheck:false,'data-lpignore':'true','data-1p-ignore':'true'} as const;

/** A native modal dialog: Escape and a click on the backdrop close it. */
function Modal({open,onClose,className,label,children}:{open:boolean;onClose():void;className:string;label:string;children:ReactNode}){
  const ref=useRef<HTMLDialogElement>(null);
  useEffect(()=>{const dialog=ref.current;if(!dialog)return;if(open&&!dialog.open)dialog.showModal();if(!open&&dialog.open)dialog.close();},[open]);
  return <dialog ref={ref} className={className} aria-label={label}
    onCancel={e=>{e.preventDefault();e.stopPropagation();onClose();}}
    onMouseDown={e=>{if(e.target===e.currentTarget)onClose();}}>{open?children:null}</dialog>;
}

const Glyph=({provider}:{provider:ConnectProvider})=><span className="llm-glyph" aria-hidden="true">{BRANDS[provider].letter}</span>;
const Spinner=()=><span className="spinner-ring" aria-hidden="true"/>;
const ErrorBox=({text}:{text:string})=><p className="llm-error" role="alert">{text}</p>;

function ProviderConnectBody({api,provider,status,keys,changed}:{api:Api;provider:ConnectProvider;status:OAuthStatus;keys:Keys;changed():void}){
  const brand=BRANDS[provider];
  const oauth=useOAuthFlow(api,changed);
  const ant=useAntigravityFlow(api,changed);
  const connected=isConnected(provider,status,keys);
  // When already connected, Reconnect opens the sign-in again (an expired token, another account) without a disconnect.
  const [reconnect,setReconnect]=useState(false);
  const op=brand.oauthProvider;
  if(connected&&!reconnect)return <div className="llm-body">
    <p className="llm-ok"><span aria-hidden="true">✓</span> {brand.label} is connected</p>
    <div className="llm-actions">
      <button type="button" className="button secondary" onClick={()=>setReconnect(true)}>Reconnect</button>
      <button type="button" className="button secondary llm-danger" disabled={oauth.disconnecting||ant.loading}
        onClick={()=>{if(provider==='antigravity')void ant.disconnect();else if(op)void oauth.disconnect(op);}}>
        {oauth.disconnecting||ant.loading?<Spinner/>:null} Disconnect</button>
    </div>
  </div>;
  if(brand.device)return <GrokConnect oauth={oauth}/>;
  if(provider==='antigravity')return <AntigravityConnect ant={ant}/>;
  if(brand.tokenPaste)return <AnthropicConnect oauth={oauth}/>;
  return <OAuthConnect oauth={oauth} provider={op as 'gemini'|'openai'} label={brand.label}/>;
}

type Flow=ReturnType<typeof useOAuthFlow>;

function OAuthConnect({oauth,provider,label}:{oauth:Flow;provider:'gemini'|'openai';label:string}){
  const waiting=oauth.step==='waiting'&&oauth.provider===provider;
  const submit=()=>void oauth.finishManual(provider,oauth.callbackInput);
  return <div className="llm-body">
    {oauth.step==='success'?<p className="llm-ok"><span aria-hidden="true">✓</span> Connected successfully!</p>:<>
      <p className="llm-help">Click <strong>Connect {label}</strong>, sign in with your <strong>{label}</strong> account, then paste the <code>localhost:1455/auth/callback?code=...</code> URL from the address bar.</p>
      {!waiting&&oauth.step!=='exchanging'?<button type="button" className="button primary llm-wide" onClick={()=>void oauth.startOAuth(provider)}>Connect {label}</button>:null}
      {waiting||oauth.step==='exchanging'?<div className="llm-body">
        <p className="llm-wait"><Spinner/>{oauth.step==='exchanging'?'Exchanging tokens...':'Waiting for login - paste callback URL below'}
          {oauth.url?<a href={oauth.url} target="_blank" rel="noreferrer">Reopen</a>:null}</p>
        <div className="llm-paste">
          <input type="text" name="oauth-callback" {...NO_AUTOFILL} value={oauth.callbackInput} placeholder="Paste callback URL..."
            onChange={e=>oauth.setCallbackInput(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&oauth.callbackInput.trim())submit();}}/>
          <button type="button" className="button primary" disabled={!oauth.callbackInput.trim()} onClick={submit}>Submit</button>
        </div>
      </div>:null}
    </>}
    {oauth.step==='error'?<ErrorBox text={oauth.errorMsg||'Authentication failed'}/>:null}
  </div>;
}

function GrokConnect({oauth}:{oauth:Flow}){
  const waiting=oauth.step==='waiting'&&oauth.provider==='xai';
  return <div className="llm-body">
    {oauth.step==='success'?<p className="llm-ok"><span aria-hidden="true">✓</span> Connected with Grok!</p>
      :!waiting?<button type="button" className="button primary llm-wide" onClick={()=>void oauth.startOAuth('xai')}>Connect with Grok</button>
      :<div className="llm-body">
        {oauth.deviceInfo?<div className="llm-code"><span>Approval code</span><strong>{oauth.deviceInfo.userCode}</strong></div>:null}
        <div className="llm-actions">
          <button type="button" className="button secondary" onClick={()=>void navigator.clipboard?.writeText(oauth.deviceInfo?.userCode||'')}>Copy code</button>
          {oauth.url?<a className="button primary" href={oauth.url} target="_blank" rel="noreferrer">Open xAI page</a>:null}
        </div>
        <p className="llm-wait"><Spinner/>Waiting for approval on xAI...</p>
      </div>}
    {oauth.step==='error'?<ErrorBox text={oauth.errorMsg||'Authentication failed'}/>:null}
  </div>;
}

function AnthropicConnect({oauth}:{oauth:Flow}){
  const submit=()=>void oauth.finishManual('anthropic',oauth.callbackInput);
  return <div className="llm-body">
    <p className="llm-help">Run <code>claude setup-token</code> in your terminal, then paste the generated token below.</p>
    <div className="llm-paste">
      <input type="text" name="anthropic-token" {...NO_AUTOFILL} value={oauth.callbackInput} placeholder="sk-ant-oat-..."
        onChange={e=>oauth.setCallbackInput(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&oauth.callbackInput.trim())submit();}}/>
      <button type="button" className="button primary" disabled={!oauth.callbackInput.trim()} onClick={submit}>Connect</button>
    </div>
    {oauth.step==='success'?<p className="llm-ok"><span aria-hidden="true">✓</span> Connected!</p>:null}
    {oauth.step==='error'?<p className="llm-error-text" role="alert">{oauth.errorMsg}</p>:null}
  </div>;
}

function AntigravityConnect({ant}:{ant:ReturnType<typeof useAntigravityFlow>}){
  return <div className="llm-body">
    <p className="llm-help">Click <strong>Connect Google Account</strong>, approve access, then paste the <code>localhost:1455/auth/callback?code=...</code> URL below.</p>
    <button type="button" className="button primary llm-wide" disabled={ant.loading} onClick={()=>void ant.connect()}>{ant.loading?<Spinner/>:null} Connect Google Account</button>
    {ant.pollState||ant.paste?<div className="llm-paste">
      <input type="text" name="antigravity-callback" {...NO_AUTOFILL} value={ant.paste} placeholder="Paste callback URL..."
        onChange={e=>ant.setPaste(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&ant.paste.trim())void ant.submit();}}/>
      <button type="button" className="button primary" disabled={!ant.paste.trim()} onClick={()=>void ant.submit()}>Submit</button>
    </div>:null}
    {ant.pollState?<p className="llm-wait"><Spinner/>Waiting for callback...</p>:null}
    {ant.error?<ErrorBox text={ant.error}/>:null}
  </div>;
}

export function ProviderConnectDialog({api,provider,status,keys,changed,onClose}:{api:Api;provider:ConnectProvider;status:OAuthStatus;keys:Keys;changed():void;onClose():void}){
  const brand=BRANDS[provider];
  return <Modal open onClose={onClose} className="llm-dialog" label={`Connect ${brand.label}`}>
    <div className="llm-dialog-head">
      <Glyph provider={provider}/>
      <div><h3>Connect {brand.label}</h3>{brand.capability?<span className="llm-tag">{brand.capability}</span>:null}</div>
      <button type="button" className="icon-button llm-close" aria-label="Close" onClick={onClose}><span className="glyph">×</span></button>
    </div>
    <div className="llm-dialog-body"><ProviderConnectBody api={api} provider={provider} status={status} keys={keys} changed={changed}/></div>
  </Modal>;
}

function KeyRow({api,provider,settings,status,changed}:{api:Api;provider:LlmProvider;settings:LlmSettings|null;status:OAuthStatus;changed():void}){
  const [value,setValue]=useState('');
  const [error,setError]=useState('');
  const hasKey=!!settings?.keys[provider];
  const hasOAuth=provider!=='kimi'&&oauthUsable(status[provider]);
  async function save(key:string){
    setError('');
    try{await saveLlmKey(api,provider,key);setValue('');changed();}catch(e){setError((e as Error).message);}
  }
  const commit=()=>{const key=dedupApiKeyInput(value).trim();if(key)void save(key);};
  return <div className="llm-key-row">
    <label htmlFor={`llm-key-${provider}`}>{PROVIDER_LABEL[provider]}</label>
    <input id={`llm-key-${provider}`} type="password" name={`key-${provider}`} {...NO_AUTOFILL} value={value}
      placeholder={hasKey?'API key set':KEY_PLACEHOLDER[provider]} onChange={e=>setValue(dedupApiKeyInput(e.target.value))}
      onBlur={commit} onKeyDown={e=>{if(e.key==='Enter')commit();}}/>
    {hasKey?<button type="button" className="text-button" onClick={()=>void save('')}>Remove</button>:null}
    <span className={`llm-dot${hasKey||hasOAuth?' on':''}`} title={hasOAuth?'Connected via subscription':hasKey?'API key set':'Not connected'}/>
    {error?<p className="llm-error-text" role="alert">{error}</p>:null}
  </div>;
}

export function ModelConnectModal({api,open,onClose,initialProvider}:{api:Api;open:boolean;onClose():void;initialProvider?:ConnectProvider}){
  const {status,settings,refresh}=useLlmStatus(api);
  const [guide,setGuide]=useState<ConnectProvider|null>(null);
  useEffect(()=>{if(open&&initialProvider)setGuide(initialProvider);if(!open)setGuide(null);},[open,initialProvider]);
  useEffect(()=>{if(open)refresh();},[open,refresh]);
  const keys:Keys=settings?.keys||{};
  return <Modal open={open} onClose={onClose} className="llm-connections" label="All Connections">
    <div className="llm-dialog-head">
      <div><h2>All Connections</h2><p>Manage every provider in one place - subscriptions and API keys.</p></div>
      <button type="button" className="icon-button llm-close" aria-label="Close" onClick={onClose}><span className="glyph">×</span></button>
    </div>
    <div className="llm-dialog-body">
      <section>
        <h3>Use your subscription</h3>
        <div className="llm-cards">{CONNECT_PROVIDERS.map(provider=>{
          const brand=BRANDS[provider],connected=isConnected(provider,status,keys);
          return <button type="button" key={provider} className={`llm-card${connected?' connected':''}`} onClick={()=>setGuide(provider)}>
            <Glyph provider={provider}/>
            <span className="llm-card-copy"><strong>{brand.label}{brand.capability?<span className="llm-tag">{brand.capability}</span>:null}</strong>
              {connected?<span className="llm-card-ok">✓ Connected</span>:<span className="llm-card-connect">Connect →</span>}</span>
          </button>;
        })}</div>
      </section>
      <section>
        <h3>API Keys</h3>
        <div className="llm-keys">{LLM_PROVIDERS.map(provider=><KeyRow key={provider} api={api} provider={provider} settings={settings} status={status} changed={refresh}/>)}</div>
      </section>
    </div>
    <div className="llm-footer"><button type="button" className="button primary" onClick={onClose}>Done</button></div>
    {guide?<ProviderConnectDialog api={api} provider={guide} status={status} keys={keys} changed={refresh} onClose={()=>setGuide(null)}/>:null}
  </Modal>;
}
