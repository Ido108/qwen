import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import ts from 'typescript';
const load=async name=>{
  const source=readFileSync(new URL(`../src/${name}`,import.meta.url),'utf8');
  const code=ts.transpileModule(source,{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.ESNext}}).outputText;
  return import('data:text/javascript;base64,'+Buffer.from(code).toString('base64'));
};
const {modelLabel,pageTitle}=await load('videoModels.ts');
const {videoSeconds}=await load('duration.ts');

test('a model title is shown without pictographs and with its precision in capitals',()=>{
  assert.equal(modelLabel('⛩️\u{1f480} DaSiWa MiniMax H3 \u{1f480}⛩️ · DaSiWa Hybrid v4 Turbo · int8'),'DaSiWa MiniMax H3 · DaSiWa Hybrid v4 Turbo · INT8');
  assert.equal(modelLabel('H3 Eros Max · beta6 · bf16'),'H3 Eros Max · beta6 · BF16');
  assert.equal(modelLabel('10eros_Max_Int8_ref2va_beta2 · v1.1 · int8'),'10eros_Max_Int8_ref2va_beta2 · v1.1 · INT8');
  for(const precision of ['fp8','fp32','nvfp4','fp8_scaled'])assert.equal(modelLabel(`Model · ${precision}`),`Model · ${precision.toUpperCase()}`);
});
test('a catalog title stays as it is',()=>{
  for(const title of ['MiniMax H3 · INT8','MiniMax H3 · Q8_0','10Eros-Max Ref2VA · Q4_K_M','Sulphur-3 · Q4_K_M','MiniMax H3 · INT8 · runs as INT8','LTX 2.5 · 8 steps','FastH3 V2','int8','h3-gguf-q4'])assert.equal(modelLabel(title),title);
});
test('a title that is only pictographs, or missing, is returned unchanged',()=>{
  assert.equal(modelLabel('\u{1f480}'),'\u{1f480}');
  assert.equal(modelLabel(''),'');
  assert.equal(modelLabel(undefined),undefined);
  assert.equal(modelLabel('\u{1f480} · v1 · bf16'),'v1 · BF16');
});
test('the model list of a page uses the same label',()=>{
  assert.equal(pageTitle({id:'a',kind:'video',family:'minimax-h3',title:'\u{1f480} Mix · fp8'},'create'),'Mix · FP8');
  assert.equal(pageTitle({id:'b',kind:'multi-reference',family:'ltx25-msr',title:'LTX 2.5 MSR V2 · INT8'},'create'),'LTX 2.5 · INT8');
  assert.equal(pageTitle({id:'b',kind:'multi-reference',family:'ltx25-msr',title:'LTX 2.5 MSR V2 · INT8'},'references'),'LTX 2.5 MSR V2 · INT8');
});
test('a video length is written in one format',()=>{
  assert.equal(videoSeconds(124/24),'5.2 s');
  assert.equal(videoSeconds(362/24),'15.1 s');
  assert.equal(videoSeconds(719/24),'30.0 s');
  assert.equal(videoSeconds(73/24),'3.0 s');
});
