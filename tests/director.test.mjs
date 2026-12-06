import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import ts from 'typescript';

const source=readFileSync(new URL('../src/director/directorTypes.ts',import.meta.url),'utf8');
const file=ts.createSourceFile('directorTypes.ts',source,ts.ScriptTarget.ES2022,true);
const types=new Map();
for(const node of file.statements)if(ts.isTypeAliasDeclaration(node))types.set(node.name.text,node.type);
const fixture=JSON.parse(readFileSync(new URL('./fixtures/director/project_view.json',import.meta.url),'utf8'));

function members(node){
  if(ts.isTypeReferenceNode(node)&&types.has(node.typeName.getText(file)))return members(types.get(node.typeName.getText(file)));
  return ts.isTypeLiteralNode(node)?node.members:null;
}

/** Walks a value against a type node by key names: every key of an object type is present unless optional, and no
 * key is extra. Unions follow their non-null member; arrays and Record<string,T> follow their element type. */
function check(value,node,path,problems){
  if(value===null||value===undefined)return;
  if(ts.isParenthesizedTypeNode(node))return check(value,node.type,path,problems);
  if(ts.isUnionTypeNode(node)){
    const nonNull=node.types.filter(t=>!(ts.isLiteralTypeNode(t)&&t.literal.kind===ts.SyntaxKind.NullKeyword));
    const objects=nonNull.filter(t=>members(t)||ts.isArrayTypeNode(t));
    if(objects.length===1)check(value,objects[0],path,problems);
    return;
  }
  if(ts.isArrayTypeNode(node)){
    if(!Array.isArray(value))return problems.push(`${path}: expected an array`);
    value.forEach((item,index)=>check(item,node.elementType,`${path}[${index}]`,problems));
    return;
  }
  if(ts.isTypeReferenceNode(node)&&node.typeName.getText(file)==='Record'){
    for(const [key,item] of Object.entries(value))check(item,node.typeArguments[1],`${path}.${key}`,problems);
    return;
  }
  const list=members(node);
  if(!list)return;
  if(typeof value!=='object'||Array.isArray(value))return problems.push(`${path}: expected an object`);
  const declared=new Map(list.map(m=>[m.name.getText(file),m]));
  for(const [key,member] of declared)if(!member.questionToken&&!(key in value))problems.push(`${path}: missing ${key}`);
  for(const key of Object.keys(value)){
    if(!declared.has(key))problems.push(`${path}: ${key} is not in the type`);
    else check(value[key],declared.get(key).type,`${path}.${key}`,problems);
  }
}

test('the ProjectView fixture has exactly the keys of the TypeScript types, all the way down',()=>{
  const problems=[];
  check(fixture,types.get('ProjectView'),'ProjectView',problems);
  assert.deepEqual(problems,[]);
});

test('the fixture reaches every nested view type, so the check above covers them',()=>{
  const reached=new Set();
  const walk=node=>{
    if(!node)return;
    if(ts.isTypeReferenceNode(node)){
      const name=node.typeName.getText(file);
      if(types.has(name)&&!reached.has(name)){reached.add(name);walk(types.get(name));}
      node.typeArguments?.forEach(walk);
    }
    else node.forEachChild(walk);
  };
  walk(types.get('ProjectView'));
  for(const name of ['PartView','TakeView','QaVerdict','QaProblem','ShotSpan','Validation','Issue','AnalysisView','SpeakerView',
    'LineView','Word','Section','Cast','Character','CharacterVoice','CharacterReference','Input','Options','AudioInput',
    'ReferenceInput','ExactWords','ChatView','Estimate','FinalView','Activity','StepView','MergeSuggestion'])assert.ok(reached.has(name),name);
});

test('a key the types do not know, or a missing key, is reported',()=>{
  const broken=structuredClone(fixture);
  broken.parts[0].takes[0].extra=1;
  delete broken.parts[1].validation;
  const problems=[];
  check(broken,types.get('ProjectView'),'ProjectView',problems);
  assert.deepEqual(problems,['ProjectView.parts[0].takes[0]: extra is not in the type','ProjectView.parts[1]: missing validation']);
});

// ---- directorState.ts: the page state table of design 15.2, labels and estimates ----
const stateSource=readFileSync(new URL('../src/director/directorState.ts',import.meta.url),'utf8');
const stateCode=ts.transpileModule(stateSource,{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.ESNext}}).outputText;
const ds=await import('data:text/javascript;base64,'+Buffer.from(stateCode).toString('base64'));

const view=patch=>({...structuredClone(fixture),...patch});
const steps=list=>list.map(([name,state,error=null])=>({name,state,seconds:null,error}));

test('page states: every row of the 15.2 table as a pure function of the ProjectView',()=>{
  const row=(v,connected=true)=>{const s=ds.pageState(v,connected);return [s.key,s.panel,s.main?.label??null,s.formReadOnly];};
  assert.deepEqual(row(null),['none','projects','Make the video',false]);
  assert.deepEqual(row(null,false),['no_model','projects','Connect a model',false]);
  assert.deepEqual(row(view({state:'draft',activity:null}),false),['no_model','empty','Connect a model',false]);
  assert.deepEqual(row(view({state:'draft',activity:null})),['draft','empty','Make the video',false]);
  assert.deepEqual(row(view({state:'running',activity:{step:'transcribe',text:'',started_at:0}})),['running_analysis','analysis','Pause',true]);
  assert.deepEqual(row(view({state:'waiting',waiting_for:'review_cast',activity:null})),['waiting_review_cast','cast','Continue',false]);
  assert.deepEqual(row(view({state:'waiting',waiting_for:'design_pick',activity:null})),['waiting_design_pick','cast','Continue',false]);
  assert.deepEqual(row(view({state:'running',activity:{step:'write',text:'',started_at:0}})),['running_plan','plan','Pause',true]);
  assert.deepEqual(row(view({state:'waiting',waiting_for:'approve_render',activity:null})),['waiting_approve_render','plan','Approve and render',false]);
  assert.deepEqual(row(view({state:'running',activity:{step:'render',text:'',started_at:0}})),['running_render','plan','Pause',true]);
  assert.deepEqual(row(view({state:'running',activity:{step:'assemble',text:'',started_at:0}})),['running_assemble','video',null,true]);
  assert.deepEqual(row(view({state:'done',activity:null})),['done','video','Build again',false]);
  assert.deepEqual(row(view({state:'paused',activity:null,steps:steps([['transcribe','done'],['write','pending']])})),['paused','plan','Continue',false]);
  const blocked=ds.pageState(view({state:'blocked',activity:null,blocked:{reason:'audio_tools',message:null}}),true);
  assert.deepEqual([blocked.key,blocked.main.label,blocked.banner],['blocked','Install voice separation','Voice separation is not installed.']);
  const failed=ds.pageState(view({state:'failed',activity:null,steps:steps([['transcribe','failed','The words could not be read.']])}),true);
  assert.deepEqual([failed.key,failed.panel,failed.main.label,failed.banner],['failed','analysis','Try again','The words could not be read.']);
});

test('Build again is enabled only after a change to the finished video',()=>{
  const parts=fixture.parts.map(p=>({...p,needs_rewrite:false,outdated:false}));
  assert.equal(ds.pageState(view({state:'done',activity:null,parts,final:{state:'ready',url:'/x.mp4',frames:10}}),true).main.enabled,false);
  parts[1].outdated=true;
  assert.equal(ds.pageState(view({state:'done',activity:null,parts,final:{state:'ready',url:'/x.mp4',frames:10}}),true).main.enabled,true);
  assert.equal(ds.pageState(view({state:'done',activity:null,final:{state:'outdated',url:'/x.mp4',frames:10}}),true).main.enabled,true);
});

test('every blocked reason has its plain words and the one action that unblocks it',()=>{
  for(const reason of ['connect_llm','elevenlabs_key','audio_tools','disk_space','app_rendering_cloud']){
    const s=ds.pageState(view({state:'blocked',activity:null,blocked:{reason,message:null}}),true);
    assert.equal(s.main.label,ds.BLOCKED[reason].action);
    assert.ok(s.banner);
  }
});

test('the step strip labels and the Render count',()=>{
  const v=view({state:'running',steps:steps([['transcribe','done'],['cast','done'],['write','done'],['render','running']])});
  const strip=ds.stepStrip(v);
  const passed=v.parts.filter(p=>p.state==='passed').length;
  assert.deepEqual(strip.map(s=>s.label),['Analysis','Cast','Plan',`Render ${passed}/${v.parts.length}`,'Video']);
  assert.deepEqual(strip.map(s=>s.state),['done','done','done','running','waiting']);
  assert.deepEqual(ds.stepStrip(null).map(s=>s.label),['Analysis','Cast','Plan','Render','Video']);
});

test('the render estimate and the time labels',()=>{
  assert.equal(ds.renderTime(20),'about 1 min of rendering');
  assert.equal(ds.renderTime(45*60),'about 45 min of rendering');
  assert.equal(ds.renderTime(2*3600+5*60),'about 2 h 5 min of rendering');
  assert.equal(ds.clock(65.25),'1:05.3');
  assert.equal(ds.clock(0),'0:00.0');
  assert.equal(ds.partsText([3]),'part 3');
  assert.equal(ds.partsText([4,2,3]),'parts 2 to 4');
  assert.equal(ds.partsText([1,3,5]),'parts 1, 3 and 5');
  assert.equal(ds.sizeText(3.2e9),'3.2 GB');
  assert.equal(ds.sizeText(40e6),'40 MB');
});

test('Use anyway only for a needs_you part whose take has only soft problems',()=>{
  const take=problems=>({take:1,status:'succeeded',job_id:'x',qa:{verdict:'problems',severity:'soft',problems,second_check:null}});
  const part={...fixture.parts[0],state:'needs_you'};
  assert.equal(ds.canUseAnyway(part,take([{class:'off_style',shot:1,detail:null}])),true);
  assert.equal(ds.canUseAnyway(part,take([{class:'child_like',shot:1,detail:null}])),false);
  assert.equal(ds.canUseAnyway({...part,state:'passed'},take([{class:'off_style',shot:1,detail:null}])),false);
  assert.equal(ds.problemText({class:'off_model',shot:2,detail:null}),'Shot 2: does not look like the character');
});

test('shot texts split and join back to the same writer prompt, and tokens show as names',()=>{
  const prompt=fixture.parts[0].writer_prompt;
  const shots=ds.splitShots(prompt);
  assert.equal(shots.length,3);
  assert.equal(ds.joinShots(shots),prompt);
  const names={C1:'Kai'};
  assert.equal(ds.namesToTokens(ds.tokensToNames(prompt,names),names),prompt);
  assert.match(ds.tokensToNames(prompt,names),/\{Kai\} walks/);
});

test('restoreJob and viewJob open the Director page for an audio-stems job',()=>{
  const main=readFileSync(new URL('../src/main.tsx',import.meta.url),'utf8');
  const body=name=>main.slice(main.indexOf(`function ${name}(`),main.indexOf('\n',main.indexOf(`function ${name}(`)+400));
  assert.match(main,/function restoreJob\(saved:SavedJob\)\{[\s\S]*?if\(saved\.kind==='audio-stems'\)\{showVideo\('director'\);return;\}/);
  assert.match(body('viewJob'),/'audio-stems'\]\.includes\(saved\.kind\|\|''\)\)\{restoreJob\(saved\)/);
});

test('the preview and final players are reloaded only when their picture can change, not on every revision',()=>{
  const base=view({});
  const key=ds.mediaKey(base);
  assert.equal(ds.mediaKey({...base,revision:base.revision+40,title:'Another title'}),key);
  const finished=structuredClone(base);finished.parts[2].takes=[{...finished.parts[0].takes[0],chosen:false}];
  assert.notEqual(ds.mediaKey(finished),key);
  const chosen=structuredClone(base);chosen.parts[0].takes=[{...chosen.parts[0].takes[0],chosen:false},{...chosen.parts[0].takes[0],take:2,chosen:true}];
  assert.notEqual(ds.mediaKey(chosen),key);
  assert.notEqual(ds.mediaKey({...base,final:{state:'ready',url:'/x',frames:288}}),key);
});
