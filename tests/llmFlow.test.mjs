import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync,readdirSync} from 'node:fs';
import ts from 'typescript';

const source=readFileSync(new URL('../src/llm/oauthMachine.ts',import.meta.url),'utf8');
const code=ts.transpileModule(source,{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.ESNext}}).outputText;
const m=await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64'));

/** Timers that run only when the test moves the clock; async callbacks get their promises settled after each tick. */
function fakeTimers(){
  let now=0,next=1;const jobs=new Map();
  const timers={
    setInterval:(run,ms)=>{const id=next++;jobs.set(id,{run,ms,at:now+ms,every:true});return id;},
    clearInterval:id=>jobs.delete(id),
    setTimeout:(run,ms)=>{const id=next++;jobs.set(id,{run,ms,at:now+ms,every:false});return id;},
  };
  async function advance(ms){
    const end=now+ms;
    for(;;){
      const due=[...jobs.entries()].filter(([,j])=>j.at<=end).sort((a,b)=>a[1].at-b[1].at)[0];
      if(!due)break;
      const [id,job]=due;now=job.at;
      if(job.every)job.at+=job.ms;else jobs.delete(id);
      job.run();
      for(let i=0;i<20;i++)await Promise.resolve();
    }
    now=end;
  }
  return {timers,advance,active:()=>jobs.size};
}

function pkceDeps(over={}){
  const clock=fakeTimers();
  const log={opened:[],polls:0,connected:[],disconnected:[],exchanged:[]};
  const answers=over.polls||[{status:'pending'}];
  const deps={
    start:async provider=>provider==='xai'
      ?{ok:true,state:'dev',userCode:'ABCD-1234',verificationUri:'https://x.ai/device',verificationUriComplete:'https://x.ai/device?c=1',expiresInMs:600000,intervalMs:1000,...over.device}
      :{authUrl:`https://auth/${provider}`,state:'st'},
    poll:async()=>{log.polls++;const a=answers.length>1?answers.shift():answers[0];if(a instanceof Error)throw a;return a;},
    exchange:async(provider,input)=>{log.exchanged.push([provider,input]);if(over.exchangeError)throw new Error(over.exchangeError);},
    disconnect:async()=>{if(over.disconnectError)throw new Error(over.disconnectError);},
    confirm:async()=>over.confirm??true,
    connected:provider=>{log.connected.push(provider);},
    disconnected:provider=>{log.disconnected.push(provider);},
    open:(url,name,features)=>log.opened.push([url,name,features]),
    timers:clock.timers,
    ...over.deps,
  };
  return {flow:new m.OAuthFlow(deps),clock,log};
}

test('intervals and timeouts as weboss',()=>{
  assert.equal(m.pollEveryMs({authUrl:'u',state:'s'}),2000);
  assert.equal(m.timeoutMs({authUrl:'u',state:'s'}),300000);
  const device={ok:true,state:'s',userCode:'c',verificationUri:'v',verificationUriComplete:'v',expiresInMs:30000,intervalMs:1000};
  assert.equal(m.pollEveryMs(device),1500);
  assert.equal(m.timeoutMs(device),60000);
  assert.equal(m.pollEveryMs({...device,intervalMs:5000}),5000);
  assert.equal(m.pollEveryMs({...device,intervalMs:0}),5000);
  assert.equal(m.timeoutMs({...device,expiresInMs:900000}),900000);
  assert.equal(m.timeoutMs({...device,expiresInMs:0}),300000);
});

test('a PKCE sign-in: popup, poll, success for 3 s, then idle',async()=>{
  const {flow,clock,log}=pkceDeps({polls:[{status:'pending'},{status:'not_found'},{status:'completed',success:true}]});
  const steps=[];flow.subscribe(s=>steps.push(s.step));
  await flow.start('openai');
  assert.deepEqual(log.opened,[['https://auth/openai','_blank','width=600,height=700']]);
  assert.equal(flow.state.step,'waiting');
  assert.equal(flow.state.url,'https://auth/openai');
  assert.equal(flow.state.provider,'openai');
  await clock.advance(1999);assert.equal(log.polls,0);
  await clock.advance(1);assert.equal(log.polls,1);
  await clock.advance(4000);
  assert.equal(log.polls,3);
  assert.equal(flow.state.step,'success');
  assert.deepEqual(log.connected,['openai']);
  await clock.advance(2000);assert.equal(log.polls,3);
  await clock.advance(1000);
  assert.equal(flow.state.step,'idle');
  await clock.advance(400000);
  assert.equal(flow.state.errorMsg,'');
  assert.equal(clock.active(),0);
});

test('a failed or denied sign-in shows the server text, else Authentication failed',async()=>{
  for(const [answer,text] of [[{status:'completed',success:false,error:'Token exchange failed (500): boom'},'Token exchange failed (500): boom'],
    [{status:'completed',success:false},'Authentication failed'],[{status:'denied',error:'xAI connection was denied'},'xAI connection was denied'],
    [{status:'expired'},'Authentication failed'],[{status:'failed',error:'down'},'down']]){
    const {flow,clock,log}=pkceDeps({polls:[answer]});
    await flow.start('xai');
    await clock.advance(1500);
    assert.equal(flow.state.step,'error');
    assert.equal(flow.state.errorMsg,text);
    await clock.advance(10000);
    assert.equal(log.polls,1);
  }
});

test('the device flow shows the code and polls at its interval',async()=>{
  const {flow,clock,log}=pkceDeps();
  await flow.start('xai');
  assert.deepEqual(flow.state.deviceInfo,{userCode:'ABCD-1234',verificationUri:'https://x.ai/device',verificationUriComplete:'https://x.ai/device?c=1',expiresInMs:600000,intervalMs:1000});
  assert.equal(flow.state.url,'https://x.ai/device?c=1');
  assert.deepEqual(log.opened[0],['https://x.ai/device?c=1','_blank','width=600,height=700']);
  await clock.advance(4500);
  assert.equal(log.polls,3);
  await clock.advance(600000);
  assert.equal(flow.state.step,'error');
  assert.equal(flow.state.errorMsg,'OAuth timed out after 5 minutes. Please try again.');
});

test('the timeout ends polling after 5 minutes; network errors keep polling',async()=>{
  const {flow,clock,log}=pkceDeps({polls:[new Error('offline')]});
  await flow.start('gemini');
  await clock.advance(299999);
  assert.equal(flow.state.step,'waiting');
  assert.equal(log.polls,149);
  await clock.advance(1);
  assert.equal(flow.state.step,'error');
  assert.equal(flow.state.errorMsg,m.TIMEOUT_TEXT);
  await clock.advance(10000);
  assert.equal(log.polls,150);
});

test('a completed poll the status does not confirm keeps polling until the timeout',async()=>{
  const {flow,clock,log}=pkceDeps({polls:[{status:'completed',success:true}],confirm:false});
  await flow.start('gemini');
  await clock.advance(6000);
  assert.equal(log.polls,3);
  assert.equal(flow.state.step,'waiting');
  assert.deepEqual(log.connected,[]);
});

test('a second start replaces the first poll',async()=>{
  const {flow,clock,log}=pkceDeps();
  await flow.start('gemini');
  await flow.start('openai');
  await clock.advance(2000);
  assert.equal(log.polls,1);
  assert.equal(flow.state.provider,'openai');
});

test('Submit: empty clears the error, a paste exchanges, a failure shows the server text',async()=>{
  const {flow,log}=pkceDeps({exchangeError:'State mismatch'});
  await flow.start('openai');
  flow.state={...flow.state,errorMsg:'old'};
  await flow.finishManual('openai','   ');
  assert.equal(flow.state.errorMsg,'');
  assert.equal(flow.state.step,'waiting');
  await flow.finishManual('openai','  http://localhost:1455/auth/callback?code=c&state=x  ');
  assert.deepEqual(log.exchanged,[['openai','http://localhost:1455/auth/callback?code=c&state=x']]);
  assert.equal(flow.state.step,'error');
  assert.equal(flow.state.errorMsg,'State mismatch');
  const ok=pkceDeps();
  await ok.flow.finishManual('anthropic','sk-ant-oat01-abc');
  assert.equal(ok.flow.state.step,'success');
  assert.deepEqual(ok.log.connected,['anthropic']);
  const unconfirmed=pkceDeps({confirm:false});
  await unconfirmed.flow.finishManual('openai','code');
  assert.equal(unconfirmed.flow.state.errorMsg,'openai connected on the server, but no openai token was returned to the UI.');
});

test('a failed start shows its error',async()=>{
  const {flow}=pkceDeps({deps:{start:async()=>{throw new Error('Use the xAI device connection flow.');}}});
  await flow.start('openai');
  assert.equal(flow.state.step,'error');
  assert.equal(flow.state.errorMsg,'Use the xAI device connection flow.');
});

test('disconnect sets idle; a failure keeps the step and sets the error',async()=>{
  const {flow,log}=pkceDeps();
  const seen=[];flow.subscribe(s=>seen.push(s.disconnecting));
  await flow.disconnect('gemini');
  assert.deepEqual(log.disconnected,['gemini']);
  assert.equal(flow.state.step,'idle');
  assert.equal(flow.state.disconnecting,false);
  assert.ok(seen.includes(true));
  const failing=pkceDeps({disconnectError:'nope'});
  failing.flow.state={...failing.flow.state,step:'success'};
  await failing.flow.disconnect('gemini');
  assert.equal(failing.flow.state.step,'success');
  assert.equal(failing.flow.state.errorMsg,'nope');
});

test('reset stops polling and clears the flow',async()=>{
  const {flow,clock,log}=pkceDeps();
  await flow.start('gemini');
  flow.setCallbackInput('abc');
  flow.reset();
  assert.deepEqual({...flow.state},{...m.idleFlow,url:'https://auth/gemini'});
  await clock.advance(10000);
  assert.equal(log.polls,0);
});

function antigravity(over={}){
  const clock=fakeTimers();
  const log={opened:[],connected:[],disconnected:0,polls:0};
  const answers=over.polls||[{status:'pending'}];
  const flow=new m.AntigravityFlow({
    start:async()=>{if(over.startError)throw new Error(over.startError);return {authUrl:'https://accounts.google.com/x',state:'ag'};},
    poll:async()=>{log.polls++;return answers.length>1?answers.shift():answers[0];},
    exchange:async()=>{if(over.exchangeError)throw new Error(over.exchangeError);return {success:true,projectId:'p-2',expiresAt:1};},
    disconnect:async()=>{},
    connected:id=>{log.connected.push(id);},disconnected:()=>{log.disconnected++;},
    open:(...args)=>log.opened.push(args),timers:clock.timers,
  });
  return {flow,clock,log};
}

test('Antigravity: named popup, poll every 2 s with no timeout, success and failure',async()=>{
  const {flow,clock,log}=antigravity({polls:[{status:'pending'},{status:'not_found'},{status:'completed',success:true,projectId:'p-1'}]});
  await flow.connect();
  assert.deepEqual(log.opened,[['https://accounts.google.com/x','antigravity_oauth','width=640,height=760,scrollbars=yes']]);
  assert.equal(flow.state.pollState,'ag');
  await clock.advance(6000);
  assert.deepEqual(log.connected,['p-1']);
  assert.equal(flow.state.pollState,null);
  await clock.advance(10000);
  assert.equal(log.polls,3);
  const failed=antigravity({polls:[{status:'completed',success:false}]});
  await failed.flow.connect();
  await failed.clock.advance(2000);
  assert.equal(failed.flow.state.error,'Connection failed.');
  const slow=antigravity();
  await slow.flow.connect();
  await slow.clock.advance(3600000);
  assert.equal(slow.flow.state.pollState,'ag');
  assert.equal(slow.flow.state.error,'');
});

test('Antigravity: paste, start error and disconnect',async()=>{
  const {flow,clock,log}=antigravity();
  await flow.connect();
  await flow.submit();
  assert.deepEqual(log.connected,[]);
  flow.setPaste(' http://localhost:1455/auth/callback?code=c&state=ag ');
  await flow.submit();
  assert.deepEqual(log.connected,['p-2']);
  assert.deepEqual({...flow.state},{loading:false,pollState:null,error:'',paste:''});
  await clock.advance(10000);
  assert.equal(log.polls,0);
  const broken=antigravity({startError:'Could not start'});
  await broken.flow.connect();
  assert.deepEqual({...broken.flow.state},{loading:false,pollState:null,error:'Could not start',paste:''});
  const bad=antigravity({exchangeError:'OAuth flow expired or not found. Start connection again.'});
  bad.flow.setPaste('x');
  await bad.flow.submit();
  assert.equal(bad.flow.state.error,'OAuth flow expired or not found. Start connection again.');
  await flow.disconnect();
  assert.equal(log.disconnected,1);
});

test('connected states follow hasProviderOAuthToken and the keys',()=>{
  const ok={connected:true,usable:true,reconnectRequired:false};
  assert.equal(m.oauthUsable(ok),true);
  assert.equal(m.oauthUsable({...ok,usable:false}),false);
  assert.equal(m.oauthUsable({...ok,reconnectRequired:true}),false);
  assert.equal(m.oauthUsable(undefined),false);
  const status={gemini:ok,openai:{...ok,usable:false},antigravity:{connected:true,source:'browser'}};
  assert.equal(m.isConnected('gemini',status,{}),true);
  assert.equal(m.isConnected('openai',status,{}),false);
  assert.equal(m.isConnected('openai',status,{openai:true}),true);
  assert.equal(m.isConnected('antigravity',status,{}),true);
  assert.equal(m.isConnected('antigravity',{antigravity:{connected:false,reconnectRequired:true,source:'none'}},{}),false);
  assert.equal(m.modeConnected('gemini','antigravity',status,{}),true);
  assert.equal(m.modeConnected('openai','antigravity',status,{}),false);
  assert.equal(m.modeConnected('openai','apiKey',status,{openai:true}),true);
  assert.equal(m.modeConnected('kimi','oauth',status,{kimi:true}),false);
  assert.equal(m.providerConnected('kimi','apiKey',status,{kimi:true}),true);
  assert.equal(m.providerConnected('anthropic','oauth',status,{}),false);
  assert.equal(m.providerConnected('anthropic','antigravity',status,{}),true);
  assert.equal(m.providerConnected('gemini','apiKey',{antigravity:status.antigravity},{}),true);
  const settings={provider:'gemini',model:'gemini-3.8-flash',authModes:{gemini:'oauth',openai:'oauth',anthropic:'oauth',xai:'apiKey',kimi:'apiKey'},keys:{}};
  assert.equal(m.selectionConnected(settings,status),true);
  assert.equal(m.selectionConnected({...settings,provider:'xai'},status),false);
  assert.equal(m.selectionConnected(null,status),false);
  assert.equal(m.selectionLabel('oauth','Gemini 3.8 Flash'),'OAuth | Gemini 3.8 Flash');
});

test('picker helpers: connections, chips and the remembered model',()=>{
  assert.deepEqual(m.authModesOf('gemini'),['oauth','antigravity','apiKey']);
  assert.deepEqual(m.authModesOf('openai'),['oauth','apiKey']);
  assert.deepEqual(m.authModesOf('kimi'),['apiKey']);
  assert.deepEqual(['gemini','openai','xai','anthropic'].map(p=>m.chipLabel(p,'oauth')),['Google','Codex','xAI','Claude']);
  assert.equal(m.chipLabel('gemini','antigravity'),'Antigravity');
  assert.equal(m.chipLabel('kimi','apiKey'),'API Key');
  const rows=['gemini-4-hydrogen','gemini-3.8-flash','gemini-3.7-flash'].map(id=>({id}));
  assert.equal(m.pickModel('gemini','oauth',rows,{}),'gemini-3.8-flash');
  assert.equal(m.pickModel('gemini','oauth',rows,{'gemini:oauth':'gemini-3.7-flash'}),'gemini-3.7-flash');
  assert.equal(m.pickModel('gemini','oauth',rows,{'gemini:oauth':'retired'}),'gemini-3.8-flash');
  assert.equal(m.pickModel('openai','oauth',[{id:'gpt-6.2-astra'},{id:'gpt-6.2-sol'}],{openai:'gpt-6.2-sol'}),'gpt-6.2-sol');
  assert.equal(m.pickModel('xai','oauth',[],{}),'');
  assert.deepEqual(m.CONNECT_PROVIDERS,['gemini','openai','xai','antigravity','anthropic']);
  assert.deepEqual(Object.values(m.BRANDS).map(b=>b.letter),['G','O','X','A','C']);
});

test('the reasoning label says none where off sends the none effort',()=>{
  assert.equal(m.reasoningLabel('grok-4.3-latest','off'),'none');
  assert.equal(m.reasoningLabel('gpt-5.6-terra','off'),'none');
  assert.equal(m.reasoningLabel('gpt-6.1-terra','off'),'none');
  assert.equal(m.reasoningLabel('gpt-6-luna','off'),'none');
  assert.equal(m.reasoningLabel('gpt-6.2-astra','off'),'off');
  assert.equal(m.reasoningLabel('claude-sonnet-5','off'),'off');
  assert.equal(m.reasoningLabel('gpt-5.6-terra','high'),'high');
});

test('a key pasted twice is cut at its second prefix',()=>{
  assert.equal(m.dedupApiKeyInput('sk-proj-abcsk-proj-abc'),'sk-proj-abc');
  assert.equal(m.dedupApiKeyInput('AIzaSyXAIzaSyX'),'AIzaSyX');
  assert.equal(m.dedupApiKeyInput('xai-1xai-1'),'xai-1');
  assert.equal(m.dedupApiKeyInput('  '),'');
  assert.equal(m.dedupApiKeyInput('plain'),'plain');
});

test('the connect UI uses no icon library and no long dashes',()=>{
  const folder=new URL('../src/llm/',import.meta.url);
  for(const name of readdirSync(folder)){
    const text=readFileSync(new URL(name,folder),'utf8');
    assert.doesNotMatch(text,/lucide|heroicons|react-icons|feather|phosphor|fontawesome/i,name);
    assert.doesNotMatch(text,/[\u2013\u2014\u2026]/,name);
  }
});
