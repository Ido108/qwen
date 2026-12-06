import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import ts from 'typescript';
const source=readFileSync(new URL('../src/kieTypes.ts',import.meta.url),'utf8');
const code=ts.transpileModule(source,{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.ESNext}}).outputText;
const kie=await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64'));
const fixture=JSON.parse(readFileSync(new URL('./fixtures/kie/catalog.json',import.meta.url),'utf8')).models;
const real=(()=>{try{return JSON.parse(readFileSync(new URL('../reference/kie-video-catalog.json',import.meta.url),'utf8')).models;}catch{return null;}})();
const byId=(list,id)=>list.find(m=>m.id===id);
const none={video:0,audio:0};

test('estimate: per second by resolution, from the duration',()=>{
  const seedance=byId(fixture,'kie:bytedance/seedance-2-5');
  assert.deepEqual(kie.estimate(seedance,kie.initialValues(seedance),none),{credits:315,usd:1.58});
  assert.deepEqual(kie.estimate(seedance,{resolution:'480p',duration:10},none),{credits:280,usd:1.4});
  // A reference video: the lower rate, and its seconds are billed too.
  assert.deepEqual(kie.estimate(seedance,{resolution:'720p',duration:5},{video:3,audio:0}),{credits:304,usd:1.52});
  assert.equal(kie.estimate(seedance,{duration:-1},none),null,'Auto length has no estimate');
  assert.equal(kie.formatEstimate({credits:315,usd:1.58}),'about 315 credits, $1.58');
});

test('estimate: flat rate from the input video, extra images, unverified prices',()=>{
  const sound=byId(fixture,'kie:bytedance/seed-audio-1-5-video-to-audio');
  assert.equal(kie.estimate(sound,{},none),null,'no video yet');
  assert.deepEqual(kie.estimate(sound,{},{video:10,audio:0}),{credits:27,usd:0.14});
  const ref=byId(fixture,'kie:fixture/reference-to-video');
  assert.deepEqual(kie.estimate(ref,{duration:'5',image_urls:['a','b','c']},none),{credits:58,usd:0.29});
  const upscale=byId(fixture,'kie:video/upscale');
  assert.deepEqual(kie.estimate(upscale,{resolution:'4K'},{video:8,audio:0}),{credits:48,usd:0.24});
});

test('estimate on the real catalog: HDR add-on, PixVerse audio, frames, no price',{skip:!real},()=>{
  const kling=byId(real,'kie:kling-4.0/keyframe-to-video');
  const values=kie.initialValues(kling);
  const base=kie.estimate(kling,{...values,resolution:'1080p',duration:5},none);
  const hdr=kie.estimate(kling,{...values,resolution:'1080p',duration:5,dynamic_range:'hdr'},none);
  assert.equal(Math.round((hdr.credits-base.credits)*10)/10,42.5);
  const pix=byId(real,'kie:pixverse-v6-max/text-to-video');
  const quiet=kie.estimate(pix,{quality:'720p',duration:5,generate_audio_switch:false},none),loud=kie.estimate(pix,{quality:'720p',duration:5,generate_audio_switch:true},none);
  assert.deepEqual([quiet.credits,loud.credits],[44,60]);
  const wan=byId(real,'kie:wan/2-2-a14b-speech-to-video-turbo');
  assert.equal(kie.estimate(wan,kie.initialValues(wan),none),null,'its price is not verified');
  assert.equal(kie.estimate(byId(real,'kie:bytedance/seedance-2-5-draft'),{},none),null);
  for(const model of real)kie.estimate(model,kie.initialValues(model),{video:5,audio:5});
});

test('when: fields of another mode are hidden and not sent; required only while shown',()=>{
  const seedance=byId(fixture,'kie:bytedance/seedance-2-5');
  const values=kie.initialValues(seedance,{first_frame_url:'a.png',prompt:'x'});
  assert.equal(values._scenario,'text');
  assert.equal(kie.visibleValues(seedance,values).first_frame_url,undefined);
  assert.equal(kie.missingField(seedance,values),null);
  const frame={...values,_scenario:'first_frame',first_frame_url:null};
  assert.equal(kie.missingField(seedance,frame).key,'first_frame_url');
  assert.equal(kie.visibleValues(seedance,{...frame,first_frame_url:'a.png'}).first_frame_url,'a.png');
});

test('the page prompt fills an empty prompt only',()=>{
  const sound=byId(fixture,'kie:bytedance/seed-audio-1-5-video-to-audio');
  assert.equal(kie.initialValues(sound,undefined,'A cat').prompt,'A cat');
  assert.equal(kie.initialValues(sound,{prompt:'Mine'},'A cat').prompt,'Mine');
  assert.equal(kie.initialValues(sound).output_format,'mp3');
});

test('groups: by vendor for a page, by first task on the Kie.ai page',()=>{
  assert.deepEqual(kie.byVendor(fixture,'references').map(([v,items])=>[v,items.map(m=>m.id)]),[['ByteDance',['kie:bytedance/seedance-2-5']],['Fixture',['kie:fixture/reference-to-video']]]);
  assert.deepEqual(kie.byTask(fixture).map(([label])=>label),['Text to video','Character reference','Upscale','Sound']);
  if(real){const all=kie.byTask(real).flatMap(([,items])=>items);assert.equal(all.length,real.length,'every model once');}
});
