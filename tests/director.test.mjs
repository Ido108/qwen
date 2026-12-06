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
