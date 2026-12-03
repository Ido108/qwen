import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import ts from 'typescript';
const source=readFileSync(new URL('../src/videoModels.ts',import.meta.url),'utf8');
const code=ts.transpileModule(source,{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.ESNext}}).outputText;
const {videoTasks,createRange,referenceRange,framesForAudio,validFrames,snapFrames,restoredAudioLength,AUDIO_FRAMES_LIMIT}=await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64'));
const h3Create=createRange({id:'h3',kind:'video',family:'minimax-h3',modes:['text','image']});
const h3Reference=referenceRange({id:'ref',kind:'reference-video',family:'minimax-h3-ref2va'});
const ltxCreate=createRange({id:'ltx',kind:'video',family:'ltx25',modes:['text','image']});
test('a followed audio always gives a length on the model grid, also past the ten minute limit',()=>{
  for(const range of [h3Create,h3Reference,ltxCreate]){
    for(const seconds of [0.5,5,15.1,30,60,179.41,179.42,180,200,240,257.21,599.45,599.47,600,3600]){
      const frames=framesForAudio(seconds,range);
      assert.ok(validFrames(frames,range,AUDIO_FRAMES_LIMIT),`${seconds} s gives ${frames} frames (step ${range.step})`);
    }
  }
  assert.equal(framesForAudio(179.41,h3Create),4306);
  assert.equal(framesForAudio(257.21,h3Reference),6176);
  assert.equal(framesForAudio(600,h3Create),14387);
  assert.equal(framesForAudio(3600,h3Reference),14387);
  assert.equal(framesForAudio(600,ltxCreate),14385);
  assert.ok(AUDIO_FRAMES_LIMIT<=14387,'the server accepts up to 14387 frames');
  assert.equal(framesForAudio(30,h3Create),736);
  assert.equal(framesForAudio(1,h3Create),h3Create.min);
});
test('a length typed or dragged lands on the model grid inside the range',()=>{
  assert.equal(snapFrames(2400,h3Create),1450);
  assert.equal(snapFrames(24,h3Create),124);
  assert.equal(snapFrames(293,h3Create),294);
  assert.equal(snapFrames(124+17,h3Create),141);
  assert.equal(snapFrames(719,h3Create),719);
  assert.equal(snapFrames(1441,ltxCreate),1441);
});
test('a restored job keeps its own length unless it followed its audio',()=>{
  assert.equal(restoredAudioLength({frames:243,audio_guide:null},h3Create),true);
  assert.equal(restoredAudioLength({frames:243,audio_guide:'song.mp3'},h3Create),false);
  assert.equal(restoredAudioLength({frames:1450,audio_guide:'song.mp3'},h3Create),false);
  assert.equal(restoredAudioLength({frames:4306,audio_guide:'song.mp3'},h3Reference),true);
  assert.equal(restoredAudioLength({frames:243,audio_guide:'song.mp3',audio_length:true},h3Create),true);
  assert.equal(restoredAudioLength({frames:4306,audio_guide:'song.mp3',audio_length:false},h3Create),false);
});
test('new LTX and H3 reference imports reach the reference page by architecture',()=>{
  assert.deepEqual(videoTasks({id:'future-distilled',kind:'video',family:'ltx25'}),['create','references']);
  assert.deepEqual(videoTasks({id:'future-dev',kind:'video',family:'ltx25'}),['create','references']);
  assert.ok(videoTasks({id:'future-ref-turbo',kind:'reference-video',family:'minimax-h3-ref2va'}).includes('references'));
  assert.deepEqual(videoTasks({id:'future-fl2va',kind:'video',family:'minimax-h3'}),['create']);
  assert.deepEqual(videoTasks({kind:'video-lora',family:'ltx25'}),[]);
});
