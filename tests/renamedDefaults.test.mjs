import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import ts from 'typescript';
const source=readFileSync(new URL('../src/renamedDefaults.ts',import.meta.url),'utf8');
const code=ts.transpileModule(source,{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.ESNext}}).outputText;
const {renamedDefaults}=await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64'));
// What the page does with each move: save under the present name when there is a value, then clear the earlier name.
function moved(store){
  const data=structuredClone(store);
  for(const move of renamedDefaults(store)){
    if(move.value)data[move.model][move.scope][move.to]=move.value;
    delete data[move.model][move.scope][move.from];
  }
  return data;
}
test('a default saved under the earlier name of the audio setting moves to the name the form uses',()=>{
  const store={h3:{video:{'Generated audio':{audio:false},Steps:{steps:8}}},ltx:{video:{'Generated audio':{audio:true}}}};
  assert.deepEqual(renamedDefaults(store),[
    {model:'h3',scope:'video',from:'Generated audio',to:'Generate audio',value:{audio:false}},
    {model:'ltx',scope:'video',from:'Generated audio',to:'Generate audio',value:{audio:true}},
  ]);
  assert.deepEqual(moved(store),{h3:{video:{Steps:{steps:8},'Generate audio':{audio:false}}},ltx:{video:{'Generate audio':{audio:true}}}});
  assert.deepEqual(renamedDefaults(moved(store)),[]);
});
test('a default already saved under the present name is kept, and the earlier one is only removed',()=>{
  const store={h3:{video:{'Generated audio':{audio:false},'Generate audio':{audio:true}}}};
  assert.deepEqual(renamedDefaults(store),[{model:'h3',scope:'video',from:'Generated audio',to:'Generate audio',value:null}]);
  assert.deepEqual(moved(store),{h3:{video:{'Generate audio':{audio:true}}}});
});
test('other pages, other settings and an empty store are left alone',()=>{
  assert.deepEqual(renamedDefaults({}),[]);
  assert.deepEqual(renamedDefaults({h3:{}}),[]);
  assert.deepEqual(renamedDefaults({h3:{video:{'Generate audio':{audio:false},Steps:{steps:8}},references:{'Generated audio':{audio:false}}}}),[]);
});
test('the video form binds the audio default under one name, the one its control shows',()=>{
  const form=readFileSync(new URL('../src/VideoTab.tsx',import.meta.url),'utf8');
  assert.ok(form.includes('"Generate audio": "audio"'));
  assert.ok(form.includes('<ResetButton label="Generate audio"'));
  assert.ok(!form.includes('"Generated audio"'));
});
