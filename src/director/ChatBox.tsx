import {useState} from 'react';
import type {ChatView} from './directorTypes';

export function ChatBox({chat,selected,onSend,disabled}:{chat:ChatView[];selected:number[];onSend:(text:string,parts:number[]|null)=>Promise<void>;disabled:boolean}){
  const [text,setText]=useState(''),[sending,setSending]=useState(false),[error,setError]=useState('');
  async function send(){
    setSending(true);setError('');
    try{await onSend(text.trim(),selected.length?selected:null);setText('');}catch(e){setError((e as Error).message);}finally{setSending(false);}
  }
  return <div className="dr-chat">
    {chat.length?<ol>{chat.slice(-8).map(m=><li key={m.id} className={m.role==='director'?'dr-director':'dr-user'} dir="auto">
      {m.role==='director'?'Director: ':''}{m.text}{m.role==='user'&&m.parts?.length?<span className="dr-muted"> (parts {m.parts.map(p=>p+1).join(', ')})</span>:null}</li>)}</ol>:null}
    <div className="dr-row">
      <input className="dr-input dr-grow" dir="auto" aria-label="Tell the Director" placeholder="Tell the Director" value={text} disabled={disabled}
        onChange={e=>setText(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&text.trim()&&!sending)void send();}}/>
      <button type="button" className="button secondary" disabled={disabled||sending||!text.trim()} onClick={()=>void send()}>{selected.length?'Send for selected parts':'Send'}</button>
    </div>
    {error?<p role="alert" className="message error">{error}</p>:null}
  </div>;
}
